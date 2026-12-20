"""Windows, truncated inputs and the rule file of the hyperparameter tuning.

Every tuning number is computed from inputs cut at `tuning_end` before anything else touches them:
targets, INCA weather (cut before the gap repair, so an interpolation never borrows an hour at or
after the cut) and AIFS tier frames. Origins are local midnights; all horizon and gap arithmetic is in
absolute hours, so a DST change inside a horizon shortens or lengthens the calendar span, never the 72 h.
The loaders are those of `data_loading.py`, called unchanged and injectable for tests.
"""

import dataclasses
import functools
import pathlib
import re
from typing import Callable, cast

import numpy as np
import pandas as pd
import yaml

from rec_forecasting_benchmark.benchmark.run import data_loading
from rec_forecasting_benchmark.benchmark.communities.community_profile import HORIZON_HOURS, TIMEZONE
from rec_forecasting_benchmark.benchmark.tuning.tuning_record import file_sha256
from rec_forecasting_benchmark.benchmark.run.weather_repair import repair_hourly_weather

FORECAST_TIER_NAME = "aifs"
RULE_SCALAR_TYPES = {
    "version": int, "tuning_end_local": str, "timezone": str, "horizon_hours": int, "grid": str,
    "training_window": str, "model_seed": int, "sampler_seed_base": int, "selection_tier": str,
    "aifs_first_origin": str, "run_label": str,
}
RULE_LIST_KEYS = ("diagnostic_tiers", "tuned_arms")
# a flat list of community ids for both targets, or one list per target ({consumption: [...], generation: [...]});
# read through transfer_communities_of / all_transfer_communities
TRANSFER_COMMUNITIES_KEY = "transfer_communities"
RULE_MAPPING_KEYS = (
    "tuning_communities", "check_blocks", "b_rule", "search", "stage1_pool", "search_spaces", "range_finding",
    "pilot", "labels", "label_simulation", "strata", "degenerate", "primary", "coverage_rule", "family_band",
    "default_identity",
)
CHECK_BLOCK_KEYS = ("block_days", "gap_rule", "dst_guard_days", "partial_block", "calendar", "b_assignment")
TARGETS = ("consumption", "generation")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclasses.dataclass
class TuningInputs:
    """Inputs of one community cut at the tuning end.

    `hourly`: `load_community_hourly` rows with `time` (UTC) before the cut; `weather`: analysis weather before the
    cut, gap-repaired after cutting; `forecast_frames`: `{issue_time (UTC): frame indexed by UTC valid time}` with
    issue and valid times before the cut, or None; `input_sha256`: `{file path: sha256}` of every file read.
    """
    hourly: pd.DataFrame
    weather: pd.DataFrame
    forecast_frames: dict | None
    input_sha256: dict[str, str]


def rule_sha256(path) -> str:
    """Hex sha256 of the rule file's bytes, the `rule_sha256` stored in every record."""
    return file_sha256(path)


def load_rule(path) -> dict:
    """Reads a tuning rule YAML and checks its structure.

    Checks that every key of `RULE_SCALAR_TYPES`, `RULE_LIST_KEYS`, `transfer_communities` and `RULE_MAPPING_KEYS`
    is present with its type, the tuning and transfer communities (disjoint per target), the check-block calendar,
    the pilot hold-out blocks, the dates `tuning_end_local` and `aifs_first_origin` (quoted `YYYY-MM-DD`, local
    dates in the rule's `timezone`), and that `horizon_hours` and `timezone` equal the module's 72 h and
    Europe/Vienna.

    Returns:
        The parsed rule as a dict.

    Raises:
        ValueError: the first structural violation, naming the key.
    """
    with open(path, encoding="utf-8") as handle:
        rule = yaml.safe_load(handle)
    if not isinstance(rule, dict):
        raise ValueError(f"{path}: rule file is not a mapping")
    expected = [*RULE_SCALAR_TYPES, *RULE_LIST_KEYS, TRANSFER_COMMUNITIES_KEY, *RULE_MAPPING_KEYS]
    missing = [key for key in expected if key not in rule]
    if missing:
        raise ValueError(f"{path}: rule file lacks keys {missing}")
    for key, expected_type in RULE_SCALAR_TYPES.items():
        if not isinstance(rule[key], expected_type) or isinstance(rule[key], bool):
            raise ValueError(f"{path}: '{key}' must be {expected_type.__name__}, got {rule[key]!r}")
    for key in RULE_LIST_KEYS:
        if not isinstance(rule[key], list):
            raise ValueError(f"{path}: '{key}' must be a list, got {rule[key]!r}")
    for key in RULE_MAPPING_KEYS:
        if not isinstance(rule[key], dict):
            raise ValueError(f"{path}: '{key}' must be a mapping, got {rule[key]!r}")
    _validate_tuning_communities(rule["tuning_communities"], path)
    _validate_transfer_communities(rule, path)
    _validate_check_blocks(rule["check_blocks"], path)
    _parse_iso_date(rule["tuning_end_local"], f"{path}: tuning_end_local")
    _parse_iso_date(rule["aifs_first_origin"], f"{path}: aifs_first_origin")
    _validate_holdout_blocks(rule["pilot"].get("holdout_blocks"), path)
    if rule["horizon_hours"] != HORIZON_HOURS:
        raise ValueError(f"{path}: horizon_hours is {rule['horizon_hours']}, the windows are built for {HORIZON_HOURS}")
    if rule["timezone"] != TIMEZONE:
        raise ValueError(f"{path}: timezone is {rule['timezone']!r}, the windows are built for {TIMEZONE!r}")
    return rule


def _parse_iso_date(value, label: str) -> pd.Timestamp:
    if not isinstance(value, str) or not ISO_DATE.fullmatch(value):
        raise ValueError(f"{label} must be a quoted YYYY-MM-DD string, got {value!r}")
    try:
        return pd.Timestamp(value)
    except ValueError as error:
        raise ValueError(f"{label} {value!r}: {error}") from error


def _validate_tuning_communities(tuning_communities: dict, path) -> None:
    for target in TARGETS:
        communities = tuning_communities.get(target)
        if not isinstance(communities, list) or not communities or not all(isinstance(community, int)
                                                                           for community in communities):
            raise ValueError(f"{path}: tuning_communities.{target} must be a non-empty list of community ids")


def _is_community_list(value) -> bool:
    return isinstance(value, list) and bool(value) and all(
        isinstance(community, int) and not isinstance(community, bool) for community in value)


def _validate_transfer_communities(rule: dict, path) -> None:
    """The flat list or the per-target mapping with exactly the two targets; per target no community is both a tuning
    and a transfer community"""
    declared = rule[TRANSFER_COMMUNITIES_KEY]
    if isinstance(declared, dict):
        if set(declared) != set(TARGETS) or not all(_is_community_list(declared[target]) for target in TARGETS):
            raise ValueError(f"{path}: '{TRANSFER_COMMUNITIES_KEY}' per target must map exactly {list(TARGETS)} to "
                             f"non-empty lists of community ids, got {declared!r}")
    elif not _is_community_list(declared):
        raise ValueError(f"{path}: '{TRANSFER_COMMUNITIES_KEY}' must be a list of community ids or one list per "
                         f"target, got {declared!r}")
    for target in TARGETS:
        both = sorted(set(transfer_communities_of(rule, target)) & set(rule["tuning_communities"][target]))
        if both:
            raise ValueError(f"{path}: {target} communities {both} are tuning and transfer communities at once")


def transfer_communities_of(rule: dict, target: str) -> list[int]:
    """The transfer communities of one target; a flat list holds for both targets"""
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}, expected one of {list(TARGETS)}")
    declared = rule[TRANSFER_COMMUNITIES_KEY]
    communities = declared[target] if isinstance(declared, dict) else declared
    return [int(community) for community in communities]


def all_transfer_communities(rule: dict) -> list[int]:
    """The union of the transfer communities over both targets, sorted"""
    return sorted({community for target in TARGETS for community in transfer_communities_of(rule, target)})


def _validate_holdout_blocks(holdout_blocks, path) -> None:
    if not isinstance(holdout_blocks, list) or not holdout_blocks:
        raise ValueError(f"{path}: pilot.holdout_blocks must be a non-empty list of {{id, start, days}}")
    spans = []
    for block in holdout_blocks:
        if not isinstance(block, dict) or set(block) != {"id", "start", "days"}:
            raise ValueError(f"{path}: pilot.holdout_blocks entries must be {{id, start, days}}, got {block!r}")
        if not isinstance(block["days"], int) or isinstance(block["days"], bool) or block["days"] < 1:
            raise ValueError(f"{path}: pilot.holdout_blocks block {block['id']} days must be a positive int")
        first = _parse_iso_date(block["start"], f"{path}: pilot.holdout_blocks block {block['id']} start")
        spans.append((first, first + pd.Timedelta(days=block["days"]), block["id"]))
    ids = [block_id for _, _, block_id in spans]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: pilot.holdout_blocks has duplicate ids {ids}")
    spans.sort()
    for (_, end, left_id), (next_start, _, right_id) in zip(spans, spans[1:]):
        if next_start < end:
            raise ValueError(f"{path}: pilot.holdout_blocks blocks {left_id} and {right_id} overlap")


def _validate_check_blocks(check_blocks: dict, path) -> None:
    missing = [key for key in CHECK_BLOCK_KEYS if key not in check_blocks]
    if missing:
        raise ValueError(f"{path}: check_blocks lacks keys {missing}")
    if not isinstance(check_blocks["block_days"], int) or check_blocks["block_days"] < 1:
        raise ValueError(f"{path}: check_blocks.block_days must be a positive int")
    calendar = check_blocks["calendar"]
    if not isinstance(calendar, list) or not all(isinstance(block, dict) and {"id", "start"} <= set(block)
                                                  for block in calendar):
        raise ValueError(f"{path}: check_blocks.calendar must be a list of {{id, start}}")
    ids = [block["id"] for block in calendar]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: check_blocks.calendar has duplicate ids {ids}")
    spans = []
    for block in calendar:
        first = _parse_iso_date(block["start"], f"{path}: check_blocks.calendar block {block['id']} start")
        spans.append((first, first + pd.Timedelta(days=check_blocks["block_days"]), block["id"]))
    spans.sort()
    for (_, end, left_id), (next_start, _, right_id) in zip(spans, spans[1:]):
        if next_start < end:
            raise ValueError(f"{path}: check_blocks.calendar blocks {left_id} and {right_id} overlap")
    known_ids = set(ids)
    assignment = check_blocks["b_assignment"]
    if not isinstance(assignment, dict):
        raise ValueError(f"{path}: check_blocks.b_assignment must be a mapping")
    for count, assigned in assignment.items():
        if not isinstance(count, int) or isinstance(count, bool):
            raise ValueError(f"{path}: check_blocks.b_assignment key {count!r} must be an int")
        if not isinstance(assigned, list) or not set(assigned) <= known_ids:
            raise ValueError(f"{path}: check_blocks.b_assignment[{count}] names blocks outside the calendar")
    if "selected_b" in check_blocks:
        selected = check_blocks["selected_b"]
        if selected is not None and (not isinstance(selected, int) or isinstance(selected, bool)
                                     or selected not in assignment):
            raise ValueError(f"{path}: check_blocks.selected_b must be null or a key of b_assignment "
                             f"{sorted(assignment)}, got {selected!r}")


def tuning_end_utc(local_date: str, timezone: str = TIMEZONE) -> pd.Timestamp:
    """The tuning cut as a UTC instant: local midnight of `local_date` (`YYYY-MM-DD`) in `timezone`."""
    return cast(pd.Timestamp, pd.Timestamp(local_date).tz_localize(timezone).tz_convert("UTC"))


def blocks_for_b(rule: dict, n_blocks: int) -> list[dict]:
    """The calendar restricted to `b_assignment[n_blocks]`, each block with its length in origins"""
    check_blocks = rule["check_blocks"]
    wanted = check_blocks["b_assignment"][n_blocks]
    by_id = {block["id"]: block for block in check_blocks["calendar"]}
    return [{"id": block_id, "start": by_id[block_id]["start"], "days": check_blocks["block_days"]}
            for block_id in sorted(wanted)]


def _local(timestamp, timezone: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(timestamp)
    return cast(pd.Timestamp, timestamp.tz_localize(timezone) if timestamp.tzinfo is None
                else timestamp.tz_convert(timezone))


def candidate_origins(first_trainable_origin, tuning_end_local, horizon_hours: int = HORIZON_HOURS,
                      timezone: str = TIMEZONE) -> pd.DatetimeIndex:
    """Daily local midnights from the first trainable origin, kept while origin + horizon <= cut (absolute hours)"""
    first_origin = _local(first_trainable_origin, timezone)
    if first_origin != first_origin.normalize():
        raise ValueError(f"the first origin {first_origin} is not a local midnight, origins are daily local midnights")
    cut = _local(tuning_end_local, timezone)
    origins = pd.date_range(first_origin, cut, freq="D", tz=timezone, inclusive="left")
    return pd.DatetimeIndex(origins[origins + pd.Timedelta(hours=horizon_hours) <= cut])


def block_origins(block: dict, timezone: str = TIMEZONE) -> pd.DatetimeIndex:
    """The block's daily origins: `days` local midnights from its `start` date in `timezone`."""
    return pd.date_range(pd.Timestamp(block["start"]), periods=block["days"], freq="D", tz=timezone)


def _blocked_by_gap(origins: pd.DatetimeIndex, spans: list[tuple[pd.Timestamp, pd.Timestamp]],
                    horizon_hours: int) -> pd.Series:
    horizon = pd.Timedelta(hours=horizon_hours)
    blocked = pd.Series(False, index=origins)
    for first, last in spans:
        clear = (origins + horizon <= first) | (origins >= last + horizon)
        blocked |= ~clear
    return blocked


def validation_origin_split(first_trainable_origin, tuning_end_local, check_blocks: list[dict],
                            horizon_hours: int = HORIZON_HOURS, timezone: str = TIMEZONE) -> dict:
    """Candidates partitioned into search, gap, check and excluded.

    A block is covered when all its origins are candidates; its origins are `check`. A block with only some
    candidates is not covered: those candidates are `excluded` (neither check nor search origins). A block without any
    candidate is skipped. The 72 h gap rule applies to the span of every covered and every partial block.
    """
    candidates = candidate_origins(first_trainable_origin, tuning_end_local, horizon_hours, timezone)
    check_block = pd.Series(dtype="int64", index=pd.DatetimeIndex([], tz=timezone))
    excluded = pd.DatetimeIndex([], tz=timezone)
    spans = []
    check_parts = []
    for block in check_blocks:
        nominal = block_origins(block, timezone)
        present = nominal.intersection(candidates)
        if len(present) == 0:
            continue
        spans.append((nominal.min(), nominal.max()))
        if len(present) == len(nominal):
            check_parts.append(pd.Series(block["id"], index=nominal))
        else:
            excluded = excluded.union(present)
    if check_parts:
        check_block = pd.concat(check_parts).sort_index()
    check = check_block.index
    open_origins = pd.DatetimeIndex(candidates.difference(check).difference(excluded))
    blocked = _blocked_by_gap(open_origins, spans, horizon_hours)
    return {
        "search": open_origins[~blocked.to_numpy()],
        "gap": open_origins[blocked.to_numpy()],
        "check": check,
        "excluded": excluded,
        "check_block": check_block,
    }


def thin_search_origins(search: pd.DatetimeIndex, n_origins: int) -> pd.DatetimeIndex:
    """Systematic, deterministic thinning that keeps the first and the last origin"""
    if n_origins < 1:
        raise ValueError(f"n_origins must be at least 1, got {n_origins}")
    if n_origins >= len(search):
        return search
    positions = np.round(np.linspace(0, len(search) - 1, n_origins)).astype(int)
    return pd.DatetimeIndex(search[positions])


def pilot_holdout_split(search: pd.DatetimeIndex, holdout_blocks: list[dict], tuning_end_local,
                        horizon_hours: int = HORIZON_HOURS, timezone: str = TIMEZONE) -> dict:
    """Hold-out blocks taken out of the search origins, each with a 72 h gap on both sides"""
    cut = _local(tuning_end_local, timezone)
    horizon = pd.Timedelta(hours=horizon_hours)
    holdout_parts = []
    spans = []
    for block in holdout_blocks:
        nominal = block_origins(block, timezone)
        outside = nominal.difference(search)
        if len(outside):
            raise ValueError(f"holdout block {block['id']} has {len(outside)} origins outside the search origins, "
                             f"first {outside[0]}")
        if (nominal + horizon > cut).any():
            raise ValueError(f"holdout block {block['id']} reaches past the cut {cut}")
        spans.append((nominal.min(), nominal.max()))
        holdout_parts.append(pd.Series(block["id"], index=nominal))
    holdout_block = pd.concat(holdout_parts).sort_index() if holdout_parts else pd.Series(
        dtype="int64", index=pd.DatetimeIndex([], tz=timezone))
    rest = pd.DatetimeIndex(search.difference(holdout_block.index))
    blocked = _blocked_by_gap(rest, spans, horizon_hours)
    return {
        "search_pilot": rest[~blocked.to_numpy()],
        "holdout": holdout_block.index,
        "holdout_gap": rest[blocked.to_numpy()],
        "holdout_block": holdout_block,
    }


def load_truncated_inputs(community_id: int, spec: dict, tuning_end_utc: pd.Timestamp, with_forecast: bool = False, *,
                          load_hourly: Callable[..., pd.DataFrame] | None = None,
                          load_weather: Callable[..., pd.DataFrame] | None = None,
                          load_coordinate: Callable[[int], tuple[float, float]] | None = None,
                          load_tier: Callable[..., dict | None] | None = None,
                          aggregates_root=None, inca_root=None, tier_root=None) -> TuningInputs:
    """Inputs cut at `tuning_end_utc` (the parameter shadows the module function of the same name).

    The three roots steer the default loaders and the files hashed into the record, so the sha always belongs to
    the file that was read. An injected loader reads wherever it likes; the roots then only name the hashed files.

    Args:
        tuning_end_utc: tz-aware cut; targets, weather and forecast issues and valid times are kept strictly
            before it. The weather is gap-repaired only after cutting.
        with_forecast: also load the `aifs` forecast tier.
        aggregates_root, inca_root, tier_root: data directories; None takes the data-root defaults.

    Returns:
        The `TuningInputs` of the community.

    Raises:
        ValueError: no targets or no weather before the cut.
        FileNotFoundError: `with_forecast` and the forecast tier file is not on disk.
    """
    aggregates_root = pathlib.Path(aggregates_root or data_loading.data_root() / data_loading.COMMUNITIES_DIRECTORY
                                   ).resolve()
    inca_root = data_loading.under_data_root(inca_root or data_loading.ANALYSIS_WEATHER_DIRECTORY).resolve()
    tier_root = data_loading.under_data_root(tier_root or data_loading.FORECAST_TIER_DIRECTORY).resolve()
    load_hourly = load_hourly or functools.partial(data_loading.load_community_hourly, aggregates_root=aggregates_root)
    load_weather = load_weather or functools.partial(data_loading.load_analysis_weather, inca_root=inca_root)
    load_coordinate = load_coordinate or data_loading.load_site_coordinate
    load_tier = load_tier or functools.partial(data_loading.load_forecast_tier, tier_root=tier_root)
    cut = pd.Timestamp(tuning_end_utc)
    lat, lon = load_coordinate(community_id)
    input_sha256 = {}

    hourly = load_hourly(community_id)
    hourly = cast(pd.DataFrame, hourly[hourly["time"] < cut].reset_index(drop=True))
    if hourly.empty:
        raise ValueError(f"community {community_id}: no hourly targets before the cut {cut}")
    _record_sha(input_sha256, data_loading.community_file(community_id, aggregates_root))

    weather = load_weather(community_id, weather_columns=spec["weather_columns"], repair=False)
    weather = cast(pd.DataFrame, weather[weather["time"] < cut].reset_index(drop=True))
    if weather.empty:
        raise ValueError(f"community {community_id}: no weather before the cut {cut}")
    weather, _ = repair_hourly_weather(weather, lat, lon)
    _record_sha(input_sha256, inca_root / f"inca_{lat:.4f}_{lon:.4f}.parquet")

    forecast_frames = None
    if with_forecast:
        frames = load_tier(community_id, FORECAST_TIER_NAME)
        if frames is None:
            raise FileNotFoundError(f"community {community_id}: forecast tier '{FORECAST_TIER_NAME}' is not on disk")
        forecast_frames = {}
        for issue, frame in frames.items():
            if issue >= cut:
                continue
            truncated = frame[frame.index < cut]
            if not truncated.empty:
                forecast_frames[issue] = truncated
        tier_file = data_loading.FORECAST_TIER_FILE_PATTERN.format(tier=FORECAST_TIER_NAME, lat=lat, lon=lon)
        _record_sha(input_sha256, tier_root / tier_file)
    return TuningInputs(hourly, weather, forecast_frames, input_sha256)


def _record_sha(input_sha256: dict, path: pathlib.Path) -> None:
    input_sha256[str(path)] = file_sha256(path)


def assert_before(inputs: TuningInputs, cut: pd.Timestamp) -> None:
    """Raises AssertionError if any target, weather or forecast time (issue or valid) is at or after `cut`."""
    cut = cast(pd.Timestamp, pd.Timestamp(cut))
    if inputs.hourly["time"].max() >= cut:
        raise AssertionError(f"hourly targets reach {inputs.hourly['time'].max()}, cut is {cut}")
    if inputs.weather["time"].max() >= cut:
        raise AssertionError(f"weather reaches {inputs.weather['time'].max()}, cut is {cut}")
    for issue, frame in (inputs.forecast_frames or {}).items():
        if issue >= cut:
            raise AssertionError(f"forecast issue {issue} is not before the cut {cut}")
        if frame.index.max() >= cut:
            raise AssertionError(f"forecast frame of issue {issue} reaches {frame.index.max()}, cut is {cut}")


def assert_tuning_community(community_id: int, target: str, rule: dict) -> None:
    """Raises ValueError unless `community_id` is a tuning community of the rule for `target`."""
    if target not in rule["tuning_communities"]:
        raise ValueError(f"unknown target '{target}'")
    if community_id not in rule["tuning_communities"][target]:
        raise ValueError(f"community {community_id} is not a tuning community for {target}: "
                         f"{rule['tuning_communities'][target]}")


def check_record_origins(origins, split: dict) -> None:
    """Raises if any origin lies in a check block, a gap or an excluded partial block"""
    origins = pd.DatetimeIndex(origins)
    if origins.tz is None:
        raise ValueError("origins must be timezone aware, a naive index never matches the split and would pass")
    for name in ("check", "gap", "excluded"):
        hit = origins.intersection(split[name])
        if len(hit):
            raise ValueError(f"{len(hit)} origins lie in the {name} set, first {hit[0]}")
