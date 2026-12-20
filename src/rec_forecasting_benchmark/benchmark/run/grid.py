"""Cell enumeration of the benchmark grid: community x target x arm x tier x window x
normalisation x seed.

A training window level is either a single length (`26w`, `336h`, `all`) or a mapping that gives a
length per target (for example 336 h consumption / 504 h generation) under one label. The level's
label is what enters `cell_id` and the persisted `window` column; `min_origin_date` restricts a level
to origins from a date on.

Three optional arm keys restrict or re-source an arm; they enter the arm's spec hash only when present,
because the hash covers the arm's entry as written:
`tiers: [aifs]` lets the arm run in the listed tiers only (on top of the covariate rule),
`min_origin_date: "2025-09-03"` skips origins before that local date on top of the window level's own,
`training_weather: {source: forecast_tier, lead_day: 2|3}` takes the history weather of a fit window
from the grid's forecast tier at that lead day instead of the analysis (see `training_weather.py`).
Two further optional arm keys are validated with them: `tuned_parameters` (`arm_tuned_parameters`) and
`communities` (`arm_communities`).
"""

import dataclasses
import glob
import hashlib
import json
import pathlib
import re

import pandas as pd
import yaml

DEFAULT_EXPERIMENT = "journal_benchmark_grid"
ONLY_KEYS = ("community_id", "target", "arm", "tier", "window", "normalisation", "seed")
WINDOW_PATTERN = re.compile(r"^(\d+)(w|d|h)$")
WINDOW_UNIT_HOURS = {"w": 168, "d": 24, "h": 1}
WINDOW_ALL = "all"
WINDOW_META_KEYS = ("label", "length", "min_origin_date")
SMOKE_ONLY_ROLE = "smoke_only"
TRAINING_WEATHER_SOURCE_FORECAST_TIER = "forecast_tier"
TRAINING_WEATHER_KEYS = ("source", "lead_day")
TRAINING_WEATHER_LEAD_DAYS = (2, 3)
TUNED_PARAMETERS_KEYS = ("record", "stage", "source")
TUNED_STAGES = ("fs", "hp")
TUNED_SOURCES = ("local", "transfer")
ANALYSIS_TIER = "analysis"
NORMALISATION_RAW = "raw"
NORMALISATION_PER_METER = "per_meter"
NORMALISATIONS = (NORMALISATION_RAW, NORMALISATION_PER_METER)
DEFAULT_NORMALISATIONS = {"roster": [NORMALISATION_RAW], "control_family": [NORMALISATION_RAW]}
# keys of the grid spec that decide what a cell predicts; everything else (which communities run,
# which other arms exist, where the output goes) is outside the cell's spec hash
NON_HASHED_ARM_KEYS = ("communities",)
HASHED_SPEC_KEYS = (
    "timezone", "horizon_hours", "origin_step_hours", "tiers", "weather_columns",
    "forecast_splice_from_lead_hour", "forecast_issue_local_hour", "forecast_tier_root",
    "forecast_tier_file_pattern", "outage", "feature_lookback_hours", "seed_parameter",
)
# optional hashed keys: they enter a hash only when the spec carries them.
# `analysis_weather_root`: directory of the INCA files (default `data_loading.ANALYSIS_WEATHER_DIRECTORY`
# under the data root).
# `forecast_gap_tier`: the forecast tier whose frames decide the forecast gap days when `tiers` holds none.
# `forecast_gap_columns`: the weather columns the gap rule checks (default `weather_columns`).
EXTENSION_HASHED_SPEC_KEYS = ("analysis_weather_root", "forecast_gap_tier", "forecast_gap_columns")


@dataclasses.dataclass(frozen=True)
class Cell:
    """One unit of the grid: the predictions of one arm for one community, target, weather tier, training
    window, normalisation and seed over every origin of the evaluation window."""

    community_id: int
    target: str
    arm: str
    tier: str
    window: str
    seed: int
    normalisation: str = NORMALISATION_RAW

    @property
    def cell_id(self) -> str:
        """`community{id}_{target}_{arm}_{tier}_{window}_{normalisation}_seed{seed}`, the file stem of the cell."""
        return (f"community{self.community_id}_{self.target}_{self.arm}_{self.tier}_{self.window}_"
                f"{self.normalisation}_seed{self.seed}")

    def as_dict(self) -> dict:
        """The cell's fields as a dict."""
        return dataclasses.asdict(self)


def experiment_name_for(spec: dict, override: str | None = None) -> str:
    """MLflow experiment name: the override, else the grid's `mlflow.experiment_name`, else the default."""
    return override or spec.get("mlflow", {}).get("experiment_name", DEFAULT_EXPERIMENT)


def load_grid_spec(path: str | pathlib.Path) -> dict:
    """Reads a grid YAML into a dict, unvalidated (validation happens in `enumerate_cells`)."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def arm_config_path(spec: dict, arm: str, target: str) -> pathlib.Path:
    """The model config of an arm and target: `arm_config_pattern` filled with the arm's `config_stem` and the target.
    A `*` in the pattern stands for the model-type folder (`config/journal_benchmark/arms/<type>/`), so the arm entries
    and their spec hashes do not name it. The pattern may match one file at most; with no match the filled pattern is
    returned, a path that does not exist, and the caller treats the config as missing."""
    filled = spec["arm_config_pattern"].format(config_stem=spec["arms"][arm]["config_stem"], target=target)
    if not any(character in filled for character in "*?["):
        return pathlib.Path(filled)
    matches = sorted(glob.glob(filled))
    if len(matches) > 1:
        raise ValueError(f"arm config pattern {filled} matches {len(matches)} files: {matches}")
    return pathlib.Path(matches[0] if matches else filled)


def normalise_window(value) -> str:
    """Canonical window length: a bare number means weeks (`26` -> `26w`); `<n>w`, `<n>d`, `<n>h` and `all`
    pass through; anything else raises ValueError."""
    value = str(value).strip()
    if value.isdigit():
        return f"{value}w"
    if value == WINDOW_ALL or WINDOW_PATTERN.match(value):
        return value
    raise ValueError(f"training window '{value}' is not <n>w, <n>d, <n>h or all")


def window_hours(window: str) -> int | None:
    """Row count of a single training window length, None for all available history"""
    window = normalise_window(window)
    if window == WINDOW_ALL:
        return None
    count, unit = WINDOW_PATTERN.match(window).groups()
    return int(count) * WINDOW_UNIT_HOURS[unit]


def parse_window_level(level) -> dict:
    """`26w`, `{label: cp, consumption: 336h, generation: 504h}` or
    `{label: 52w, length: 52w, min_origin_date: 2025-12-01}` -> a level record.

    `lengths` maps a target to its length; the key `*` is the length of every target that has no
    entry of its own. `label` is the cell identity and defaults to the single length.
    """
    if not isinstance(level, dict):
        length = normalise_window(level)
        return dict(label=length, lengths={"*": length}, min_origin_date=None)
    lengths = {target: normalise_window(value) for target, value in level.items()
               if target not in WINDOW_META_KEYS}
    if "length" in level:
        lengths["*"] = normalise_window(level["length"])
    if not lengths:
        raise ValueError(f"training window level {level} has no length")
    label = str(level.get("label") or lengths.get("*") or
                "_".join(f"{target}{value}" for target, value in sorted(lengths.items())))
    minimum = level.get("min_origin_date")
    return dict(label=label, lengths=lengths, min_origin_date=str(minimum) if minimum else None)


def level_length(level: dict, target: str) -> str:
    """The window length of a level for a target, falling back to the level's `*` length; KeyError if none."""
    lengths = level["lengths"]
    if target in lengths:
        return lengths[target]
    if "*" in lengths:
        return lengths["*"]
    raise KeyError(f"training window level '{level['label']}' has no length for target '{target}'")


def level_hours(level: dict, target: str) -> int | None:
    """Training window of a level for a target in hours; None for all available history."""
    return window_hours(level_length(level, target))


def arm_window_levels(spec: dict, arm: str, windows_override: list[str] | None = None) -> list[dict]:
    """The training window levels an arm runs: the override, else `training_windows.control_family` for the
    grid's `control_arm` (the arm that runs the window variants) and `training_windows.roster` for every other
    arm, narrowed to the arm's own `windows` list if it has one."""
    if windows_override is not None:
        return [parse_window_level(window) for window in windows_override]
    windows = spec["training_windows"]
    levels = windows["control_family"] if arm == spec["control_arm"] else windows["roster"]
    levels = [parse_window_level(level) for level in levels]
    allowed = spec["arms"][arm].get("windows")
    if allowed is None:
        return levels
    kept = [level for level in levels if level["label"] in set(allowed)]
    if not kept:
        raise ValueError(f"arm '{arm}' restricts itself to windows {allowed}, none of which the grid runs")
    return kept


def arm_runs_target(spec: dict, arm: str, target: str) -> bool:
    """An arm may declare the targets it runs; SARIMAX is consumption only"""
    allowed = spec["arms"][arm].get("targets")
    return True if allowed is None else target in set(allowed)


def all_window_levels(spec: dict, windows_override: list[str] | None = None) -> dict[str, dict]:
    """Every level of the grid by label, so a cell can resolve its own window length again"""
    levels = {}
    for arm in spec["arms"]:
        for level in arm_window_levels(spec, arm, windows_override):
            levels[level["label"]] = level
    return levels


def window_level_for(spec: dict, label: str, windows_override: list[str] | None = None) -> dict:
    """The level record of a window label; KeyError if the grid has no such level."""
    levels = all_window_levels(spec, windows_override)
    if label not in levels:
        raise KeyError(f"training window '{label}' is not a level of this grid: {sorted(levels)}")
    return levels[label]


def arm_normalisations(spec: dict, arm: str) -> list[str]:
    """The normalisations an arm runs (`raw`, `per_meter`): the `control_family` list for the grid's
    `control_arm`, the `roster` list for every other arm."""
    families = spec.get("normalisations", DEFAULT_NORMALISATIONS)
    levels = families["control_family"] if arm == spec["control_arm"] else families["roster"]
    for level in levels:
        if level not in NORMALISATIONS:
            raise ValueError(f"normalisation '{level}' is not one of {NORMALISATIONS}")
    return list(levels)


def normalisation_allows_window(spec: dict, normalisation: str, window_label: str) -> bool:
    """`normalisation_windows` restricts a level to named windows; a level without an entry runs at every window"""
    allowed = (spec.get("normalisation_windows") or {}).get(normalisation)
    return True if allowed is None else window_label in set(allowed)


def arm_seeds(spec: dict, arm: str) -> list[int]:
    """All grid seeds for a stochastic arm, the first seed only for a deterministic one."""
    seeds = [int(seed) for seed in spec["seeds"]]
    return seeds if spec["arms"][arm].get("stochastic", False) else seeds[:1]


def arm_runs_in_tier(spec: dict, arm: str, tier: str) -> bool:
    """A weather-free arm gives the same predictions in every tier, so it runs in the analysis tier
    only and the forecast tiers alias its cell.
    An arm may additionally list the only tiers it runs in; it is then never aliased into the others."""
    arm_spec = spec["arms"][arm]
    allowed_tiers = arm_spec.get("tiers")
    if allowed_tiers is not None and tier not in set(allowed_tiers):
        return False
    return tier == ANALYSIS_TIER or bool(arm_spec.get("covariates", False))


def arm_training_weather(spec: dict, arm: str) -> dict | None:
    """The arm's `training_weather` declaration, validated; None when the arm trains on the analysis"""
    declared = spec["arms"][arm].get("training_weather")
    if declared is None:
        return None
    if not isinstance(declared, dict):
        raise ValueError(f"arm '{arm}': training_weather must be a mapping, got {declared!r}")
    if set(declared) != set(TRAINING_WEATHER_KEYS):
        raise ValueError(f"arm '{arm}': training_weather needs exactly the keys {TRAINING_WEATHER_KEYS}, "
                         f"got {sorted(declared)}")
    if declared["source"] != TRAINING_WEATHER_SOURCE_FORECAST_TIER:
        raise ValueError(f"arm '{arm}': training_weather source '{declared['source']}' is not "
                         f"'{TRAINING_WEATHER_SOURCE_FORECAST_TIER}'")
    lead_day = declared["lead_day"]
    if isinstance(lead_day, bool) or lead_day not in TRAINING_WEATHER_LEAD_DAYS:
        raise ValueError(f"arm '{arm}': training_weather lead_day {lead_day!r} is not one of "
                         f"{TRAINING_WEATHER_LEAD_DAYS}")
    return dict(source=declared["source"], lead_day=int(lead_day))


def arm_min_origin_date(spec: dict, arm: str) -> str | None:
    """The arm's own first origin date (local), validated as a date; None when the arm has none"""
    declared = spec["arms"][arm].get("min_origin_date")
    if declared is None:
        return None
    try:
        return str(pd.Timestamp(str(declared)).date())
    except (ValueError, TypeError) as error:
        raise ValueError(f"arm '{arm}': min_origin_date {declared!r} is not a date") from error


def arm_tuned_parameters(spec: dict, arm: str) -> dict | None:
    """The arm's `tuned_parameters` declaration (record path pattern, stage, source), validated; None when untuned"""
    declared = spec["arms"][arm].get("tuned_parameters")
    if declared is None:
        return None
    if not isinstance(declared, dict) or set(declared) != set(TUNED_PARAMETERS_KEYS):
        raise ValueError(f"arm '{arm}': tuned_parameters needs exactly the keys {TUNED_PARAMETERS_KEYS}, "
                         f"got {declared!r}")
    if not isinstance(declared["record"], str) or not declared["record"]:
        raise ValueError(f"arm '{arm}': tuned_parameters record must be a non-empty path pattern, "
                         f"got {declared['record']!r}")
    if declared["stage"] not in TUNED_STAGES:
        raise ValueError(f"arm '{arm}': tuned_parameters stage {declared['stage']!r} is not one of {TUNED_STAGES}")
    if declared["source"] not in TUNED_SOURCES:
        raise ValueError(f"arm '{arm}': tuned_parameters source {declared['source']!r} is not one of {TUNED_SOURCES}")
    return dict(declared)


def _community_id_list(arm: str, communities, where: str) -> list[int]:
    if (not isinstance(communities, list) or not communities
            or any(isinstance(community, bool) or not isinstance(community, int) for community in communities)):
        raise ValueError(f"arm '{arm}': communities {where} must be a non-empty list of community ids, got "
                         f"{communities!r}")
    return list(communities)


def arm_communities(spec: dict, arm: str) -> dict[str, list[int]] | None:
    """The arm's own community restriction per target, validated; None when the arm has none.

    A plain list applies to every target; a mapping must name every target of the grid, so an arm can
    exclude a community for one target only."""
    declared = spec["arms"][arm].get("communities")
    if declared is None:
        return None
    targets = list(spec["targets"])
    if isinstance(declared, dict):
        if set(declared) != set(targets):
            raise ValueError(f"arm '{arm}': communities mapping needs exactly the targets {targets}, "
                             f"got {sorted(declared)}")
        return {target: _community_id_list(arm, declared[target], f"[{target}]") for target in targets}
    return {target: _community_id_list(arm, declared, "") for target in targets}


def validate_arm_restrictions(spec: dict) -> None:
    """Every arm's optional restriction keys, so a bad entry fails in a dry run and not in cell 1000"""
    for arm, arm_spec in spec["arms"].items():
        arm_training_weather(spec, arm)
        arm_min_origin_date(spec, arm)
        arm_tuned_parameters(spec, arm)
        arm_communities(spec, arm)
        tiers = arm_spec.get("tiers")
        if tiers is not None:
            if not isinstance(tiers, list) or not tiers or set(tiers) - set(spec["tiers"]):
                raise ValueError(f"arm '{arm}': tiers {tiers!r} must be a non-empty list of grid tiers "
                                 f"{list(spec['tiers'])}")


def parse_only(only: str | None) -> dict[str, set[str]]:
    """`community_id=1,2;arm=xgboost;tier=analysis;seed=1` -> allowed values per key"""
    filters = {}
    if not only:
        return filters
    for clause in only.split(";"):
        clause = clause.strip()
        if not clause:
            continue
        if "=" not in clause:
            raise ValueError(f"--only clause '{clause}' has no '='")
        key, values = clause.split("=", 1)
        key = key.strip()
        if key not in ONLY_KEYS:
            raise ValueError(f"--only key '{key}' is not one of {ONLY_KEYS}")
        parsed = {value.strip() for value in values.split(",") if value.strip()}
        if key == "window":
            parsed = {value if not value.isdigit() else f"{value}w" for value in parsed}
        filters[key] = parsed
    return filters


def matches_only(cell: Cell, filters: dict[str, set[str]]) -> bool:
    """Whether a cell passes the `--only` filters of `parse_only`."""
    return all(str(getattr(cell, key)) in values for key, values in filters.items())


def resolve_communities(spec: dict, communities_override: list[int] | None = None) -> dict[str, list[int]]:
    """Community ids per target: the admitted list, an explicit list in the spec, or the override for every target"""
    targets = list(spec["targets"])
    if communities_override is not None:
        return {target: [int(community) for community in communities_override] for target in targets}
    communities = spec["communities"]
    if communities == "admitted":
        admitted = pd.read_csv(spec["admitted_communities_csv"])
        return {target: [int(community)
                         for community in admitted.community_id[admitted[f"admitted_{target}"].astype(bool)]]
                for target in targets}
    return {target: [int(community) for community in communities] for target in targets}


def enumerate_cells(spec: dict, only: str | None = None, communities_override: list[int] | None = None,
                    windows_override: list[str] | None = None) -> list[Cell]:
    """Community major order, so one community's data is loaded once and run through every variant.

    Args:
        spec: the parsed grid spec; the arms' optional restriction keys are validated first.
        only: `--only` filter string (`community_id=1,2;arm=xgboost;...`); smoke-only arms run only when named.
        communities_override: community ids that replace the spec's `communities` for every target.
        windows_override: window levels that replace the spec's `training_windows`.

    Returns:
        The cells to run. Forecast-tier cells of weather-free arms are not among them; `alias_records` lists
        those.

    Raises:
        ValueError: an invalid arm restriction, window, normalisation or `--only` clause.
    """
    filters = parse_only(only)
    validate_arm_restrictions(spec)
    communities_by_target = resolve_communities(spec, communities_override)
    community_ids = sorted({community for members in communities_by_target.values() for community in members})
    arm_communities_by_target = {arm: arm_communities(spec, arm) for arm in spec["arms"]}
    restricted_communities_by_arm = {arm: members for arm, members in arm_communities_by_target.items()
                                    if members is not None}
    cells = []
    for community_id in community_ids:
        for target in spec["targets"]:
            if community_id not in communities_by_target[target]:
                continue
            for arm, arm_spec in spec["arms"].items():
                if arm_spec.get("role") == SMOKE_ONLY_ROLE and arm not in filters.get("arm", set()):
                    continue
                if not arm_runs_target(spec, arm, target):
                    continue
                if (arm in restricted_communities_by_arm
                        and community_id not in restricted_communities_by_arm[arm][target]):
                    continue
                for tier in spec["tiers"]:
                    if not arm_runs_in_tier(spec, arm, tier):
                        continue
                    for level in arm_window_levels(spec, arm, windows_override):
                        for normalisation in arm_normalisations(spec, arm):
                            if not normalisation_allows_window(spec, normalisation, level["label"]):
                                continue
                            for seed in arm_seeds(spec, arm):
                                cell = Cell(community_id, target, arm, tier, level["label"], seed, normalisation)
                                if matches_only(cell, filters):
                                    cells.append(cell)
    return cells


def alias_records(spec: dict, cells: list[Cell]) -> list[dict]:
    """Forecast-tier cells of the weather-free arms: not run, they reuse the analysis cell's table"""
    records = []
    for cell in cells:
        if cell.tier != ANALYSIS_TIER:
            continue
        for tier in spec["tiers"]:
            if tier == ANALYSIS_TIER or arm_runs_in_tier(spec, cell.arm, tier):
                continue
            alias = dataclasses.replace(cell, tier=tier)
            records.append(dict(alias.as_dict(), cell_id=alias.cell_id, status="alias",
                                alias_of=cell.cell_id))
    return records


def hashed_spec(spec: dict) -> dict:
    """The grid keys that decide a cell's predictions (`HASHED_SPEC_KEYS`, plus the optional
    `EXTENSION_HASHED_SPEC_KEYS` the spec carries); the input of `spec_hash` and `grid_hash`."""
    return {key: spec[key] for key in (*HASHED_SPEC_KEYS, *EXTENSION_HASHED_SPEC_KEYS) if key in spec}


def forecast_gap_tier(spec: dict) -> str | None:
    """The tier whose frames decide the forecast gap days: the first forecast tier of `tiers`, or the
    declared `forecast_gap_tier` of an analysis-only grid, so its origins stay those of the full grid"""
    forecast_tiers = [tier for tier in spec["tiers"] if tier != ANALYSIS_TIER]
    declared = spec.get("forecast_gap_tier")
    if declared is None:
        return forecast_tiers[0] if forecast_tiers else None
    if declared == ANALYSIS_TIER:
        raise ValueError("forecast_gap_tier names the analysis tier, which has no forecast frames")
    if forecast_tiers and declared != forecast_tiers[0]:
        raise ValueError(f"forecast_gap_tier '{declared}' differs from the grid's forecast tier '{forecast_tiers[0]}'")
    return declared


def forecast_gap_columns(spec: dict) -> list[str]:
    """The weather columns the forecast gap rule checks; a subset of `weather_columns`"""
    columns = list(spec.get("forecast_gap_columns") or spec["weather_columns"])
    outside = [column for column in columns if column not in spec["weather_columns"]]
    if outside:
        raise ValueError(f"forecast_gap_columns {outside} are not in weather_columns {spec['weather_columns']}")
    return columns


def spec_hash(spec: dict, cell: Cell, arm_config_text: str, start, end, window_level: dict,
              device: str | None = None, tuned: dict | None = None) -> str:
    """Hash of everything that decides this cell's predictions, so a re-run can tell a stale Parquet.

    Community lists, other arms, seed lists and the output locations are deliberately outside it;
    the arm's own spec and config text, its window level, its normalisation and the device are in.
    A tuned cell adds the resolved parameters and the sha256 of the record they came from; with `tuned=None`
    neither key is in the payload.

    Args:
        arm_config_text: the arm config file's full text, comments included.
        start, end: first and last origin day of the evaluation window.
        window_level: the resolved level record of the cell's window.
        device: device override of the run, or None.
        tuned: for tuned arms, `tuned_parameters` and `tuning_record_sha256`; None otherwise.

    Returns:
        The first 16 hex digits of the sha256 of the JSON payload.
    """
    payload = dict(
        spec=hashed_spec(spec),
        arm={key: value for key, value in spec["arms"][cell.arm].items() if key not in NON_HASHED_ARM_KEYS},
        arm_config=arm_config_text, window_level=window_level,
        normalisation=cell.normalisation, start=str(start), end=str(end), device=str(device),
    )
    if tuned is not None:
        payload["tuned_parameters"] = tuned["tuned_parameters"]
        payload["tuning_record_sha256"] = tuned["tuning_record_sha256"]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def grid_hash(spec: dict, start, end, device: str | None = None) -> str:
    """Hash of the grid definition every cell of a run shares: the spec keys that decide predictions,
    the evaluation window and the device. It names the predictions directory, so the tables of two grid
    definitions, and of a smoke run and the paper grid, never lie next to each other.
    """
    payload = dict(spec=hashed_spec(spec),
                   start=str(start), end=str(end), device=str(device))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cells_table(cells: list[Cell]) -> pd.DataFrame:
    """One row per cell: its fields plus `cell_id`."""
    return pd.DataFrame([cell.as_dict() | {"cell_id": cell.cell_id} for cell in cells])
