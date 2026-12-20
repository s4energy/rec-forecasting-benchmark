"""Evaluation of declared families of cell selectors, across prediction directories.

A family is a set of selectors (an arm at a tier, window and normalisation, in one predictions
directory) and composites (lead days taken from different selectors), the contrasts between them,
and the rules that read the contrasts out. Every family gets its own intersection sample: the
(community, target, origin) keys that every selector of the family covers and none of them failed
at. Selectors are renamed to their label, so the arm column of the statistics carries the label and
the functions of `scoring`, `inference` and `intervals` apply unchanged.

A family may declare `seeds` per selector (other seed rows are dropped and counted), `seed_invariant` per
selector (an arm whose forecast does not depend on the seed, e.g. a zero-shot model: its tables must hold one
seed per community, and a contrast against a seeded side compares that one value with the other side's seed
mean), `role` per contrast, and `outcomes` with a `band`: the primary readings, read off one simultaneous band
(`evaluate_outcomes`).

Only sufficient statistics per (cell, origin, lead day) are held, never hourly rows
(`evaluation_io.read_indexed_statistics`). The configurations are the families files under
`config/journal_benchmark/families/`; `scripts/evaluation/evaluate_families.py` is the command line.
"""

import dataclasses
import hashlib
import json
import logging
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from rec_forecasting_benchmark.benchmark.scoring import evaluation_io, inference, intervals, scoring
from rec_forecasting_benchmark.benchmark.scoring import scoring_io

LOGGER = logging.getLogger("benchmark.scoring.family_evaluation")

CELL_INDEX_FILE = scoring_io.CELL_INDEX_FILE
SUPPORTED_VERSION = 1
SOURCE_COLUMN = "source"
SOURCE_ARM_COLUMN = "source_arm"
TEMPLATE_KINDS = ("weather_cost", "roster", "correction")
LABEL_SEPARATOR = "@"
POOL_COLUMN = "_failure_pool"
DEFAULT_WINDOW = "26w"
DEFAULT_NORMALISATION = "raw"
FAMILY_KEYS = {"description", "targets", "selector_grid", "selectors", "composites", "contrasts",
               "contrast_templates", "levels", "metrics", "common_start", "interval_methods", "n_resamples",
               "seed", "identity_checks", "recovered_share", "outcome", "outcomes", "band", "require_same_device",
               "source"}
SELECTOR_KEYS = {"arm", "tier", "window", "normalisation", "source", "seeds", "seed_invariant"}
GRID_KEYS = {"arms", "tiers", "window", "normalisation", "source", "seeds"}
TEMPLATE_KEYS = {"kind", "arms", "upper", "lower", "control", "tier", "name_prefix", "levels", "metrics",
                 "by_quarter", "role", "identity_rows"}
IDENTITY_ROLE = "identity_check"
CONTRAST_KEYS = {"name", "a", "b", "levels", "metrics", "by_quarter", "role"}
OUTCOME_KEYS = {"level", "metric", "target", "effect", "gap", "precondition", "success", "harmful"}
PRECONDITION_KEYS = {"gap_ci_low_two_way_above", "max_failed_cell_share"}
SUCCESS_KEYS = {"effect_ci_high_two_way_below"}
HARMFUL_KEYS = {"effect_ci_low_two_way_above"}
RECOVERED_SHARE_KEYS = {"gap", "recovery", "level", "metric"}
OUTCOME_ENTRY_KEYS = {"contrast", "target", "level", "metric", "tier"}
BAND_KEYS = {"kind", "fallback"}
BAND_KIND = "sup_t"
BAND_FALLBACK = "bonferroni"
BAND_COVERAGE_FLOOR = 0.925
BAND_COVERAGE_SIGMAS = 1.96
BAND_COVERAGE_MIN_REPS = 2000
COVERAGE_RULE_KEYS = ("min_coverage_plus_mcse", "mcse_z", "min_reps")
UNDEFINED_READING = "undefined"
COUNTERPART_FOUND = "found"
COUNTERPART_MISSING = "missing"
TIER_DEPENDENT_READING = "tier_dependent"
ALIAS_REASON = "aliased forecast-tier cell, weather-free arm"
DEVICE_COLUMN = "device"
UNKNOWN_DEVICE = "NA"
CROSSCHECK_COLUMNS = ["ratio", "ci_low_two_way", "ci_high_two_way", "ci_low_t", "ci_low_bca",
                      "ci_low_block_percentile"]
OUTCOME_LABELS = ("success", "harmful", "null", "uninformative")
QUARTER_LEAD_DAYS = (2, 3)


class IdentityCheckError(ValueError):
    """An identity check declared `expect_identical` came out the other way round: a pipeline defect"""

    def __init__(self, message: str, table: pd.DataFrame):
        super().__init__(message)
        self.table = table


class DeviceMismatchError(ValueError):
    """A contrast of a family with `require_same_device` compares cells fitted on different devices"""


DESCRIPTIVE_WORDING = "descriptive"


class CommunityCountError(ValueError):
    """The scored communities of a target differ from the requested set; `table` holds the counts"""

    def __init__(self, message: str, table: pd.DataFrame):
        super().__init__(message)
        self.table = table


class SeedSetMismatchError(ValueError):
    """A selector declares seeds its tables lack, a seed-invariant selector holds several seeds, or the two sides
    of a contrast carry different seed sets"""


@dataclass(frozen=True)
class Selector:
    label: str
    source: str
    arm: str
    tier: str
    window: str = DEFAULT_WINDOW
    normalisation: str = DEFAULT_NORMALISATION
    seeds: tuple[int, ...] | None = None
    seed_invariant: bool = False


@dataclass
class Composite:
    """Lead days taken from different selectors: `lead_days` maps a lead day to the selector label"""
    label: str
    tier: str
    lead_days: dict[int, str]

    def parts(self) -> tuple[str, ...]:
        """The selector labels the composite is built from, each once"""
        return tuple(dict.fromkeys(self.lead_days.values()))


@dataclass
class Contrast:
    name: str
    a: str
    b: str
    levels: tuple[str, ...]
    metrics: tuple[str, ...]
    by_quarter: bool = False
    kind: str = "explicit"
    arm: str = ""
    role: str = ""
    identity_targets: tuple[str, ...] = ()

    def role_on(self, target: str) -> str:
        """`identity_check` on the targets where the rows hold by construction, else the declared role"""
        return IDENTITY_ROLE if target in self.identity_targets else self.role


@dataclass
class IdentityCheck:
    a: str
    b: str
    targets: tuple[str, ...]
    expect_identical: bool


@dataclass
class Family:
    name: str
    description: str
    targets: tuple[str, ...]
    selectors: dict[str, Selector]
    composites: dict[str, Composite]
    contrasts: list[Contrast]
    common_start: str
    interval_methods: tuple[str, ...]
    n_resamples: int
    seed: int
    identity_checks: list[IdentityCheck] = field(default_factory=list)
    recovered_share: dict | None = None
    outcome: dict | None = None
    require_same_device: bool = False
    outcomes: list[dict] | None = None
    band: dict | None = None

    def labels(self) -> list[str]:
        """Selector labels, then composite labels"""
        return list(self.selectors) + list(self.composites)

    def sample_labels(self) -> list[str]:
        """The labels of the family sample"""
        return self.labels()

    def tier_of(self, label: str) -> str:
        """Weather tier of a selector or composite label"""
        return self.selectors[label].tier if label in self.selectors else self.composites[label].tier

    def contrast(self, name: str) -> Contrast:
        """The contrast called `name`; KeyError when the family has none"""
        for contrast in self.contrasts:
            if contrast.name == name:
                return contrast
        raise KeyError(f"family {self.name} has no contrast {name!r}")


def _check_keys(spec: dict, allowed: set, where: str) -> None:
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed {sorted(allowed)}")


def _as_tuple(value, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise ValueError(f"{where} must be a list, got {value!r}")
    return tuple(value)


def _check_levels(levels: tuple, where: str) -> tuple[str, ...]:
    levels = tuple(str(level) for level in levels)
    unknown = sorted(set(levels) - set(scoring.LEVELS))
    if unknown or not levels:
        raise ValueError(f"{where}: levels {list(levels)} must be a non-empty subset of {list(scoring.LEVELS)}")
    return levels


def _check_metrics(metrics: tuple, where: str) -> tuple[str, ...]:
    metrics = tuple(metrics)
    if not metrics:
        raise ValueError(f"{where}: no metric named")
    for metric in metrics:
        inference.check_metric(metric)
    return metrics


def _template_kind(key: str, spec: dict) -> str:
    if "kind" in spec:
        if spec["kind"] not in TEMPLATE_KINDS:
            raise ValueError(f"contrast template {key!r}: kind {spec['kind']!r} is not one of {TEMPLATE_KINDS}")
        return spec["kind"]
    candidate = key
    while candidate:
        if candidate in TEMPLATE_KINDS:
            return candidate
        candidate = candidate.rpartition("_")[0]
    raise ValueError(f"contrast template {key!r}: the key (without suffix) names no kind of {TEMPLATE_KINDS}; "
                     f"give `kind:`")


def _check_seeds(value, where: str) -> tuple[int, ...]:
    seeds = _as_tuple(value, where)
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError(f"{where}: seeds must be a non-empty list of integers, got {value!r}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{where}: seeds {list(seeds)} hold a seed twice")
    return tuple(seeds)


def _optional_seeds(spec: dict, fallback: tuple[int, ...] | None, where: str) -> tuple[int, ...] | None:
    return _check_seeds(spec["seeds"], f"{where}.seeds") if "seeds" in spec else fallback


def _optional_flag(spec: dict, key: str, where: str) -> bool:
    value = spec.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"{where}.{key}: must be true or false, got {value!r}")
    return value


def _label(arm: str, tier: str) -> str:
    return f"{arm}{LABEL_SEPARATOR}{tier}"


def _expand_template(key: str, spec: dict, levels: tuple, metrics: tuple, where: str) -> list[Contrast]:
    _check_keys(spec, TEMPLATE_KEYS, where)
    kind = _template_kind(key, spec)
    arms = _as_tuple(spec.get("arms", ()), f"{where}.arms")
    if not arms:
        raise ValueError(f"{where}: no arms")
    own_levels = _check_levels(_as_tuple(spec["levels"], f"{where}.levels"), where) if "levels" in spec else levels
    own_metrics = _check_metrics(_as_tuple(spec["metrics"], f"{where}.metrics"), where) if "metrics" in spec \
        else metrics
    prefix = spec.get("name_prefix", key)
    identity_rows = spec.get("identity_rows") or {}
    _check_keys(identity_rows, {"arms", "targets"}, f"{where}.identity_rows")
    identity_arms = _as_tuple(identity_rows.get("arms", ()), f"{where}.identity_rows.arms")
    identity_targets = _as_tuple(identity_rows.get("targets", ()), f"{where}.identity_rows.targets")
    contrasts = []
    for arm in arms:
        if kind == "roster":
            if "control" not in spec:
                raise ValueError(f"{where}: a roster template needs `control`")
            first, second = _label(arm, spec.get("tier", "aifs")), spec["control"]
        else:
            if kind == "correction" and not ("upper" in spec and "lower" in spec):
                raise ValueError(f"{where}: a correction template needs `upper` and `lower`")
            first = spec.get("upper", "{arm}@aifs").format(arm=arm)
            second = spec.get("lower", "{arm}@analysis").format(arm=arm)
        if first == second:
            continue
        contrasts.append(Contrast(f"{prefix}_{arm}", first, second, own_levels, own_metrics,
                                  bool(spec.get("by_quarter", False)), kind, arm,
                                  str(spec.get("role", "")), identity_targets if arm in identity_arms else ()))
    return contrasts


def _expand_family(name: str, spec: dict, defaults: dict) -> Family:
    where = f"family {name}"
    _check_keys(spec, FAMILY_KEYS, where)
    merged = {**defaults, **spec}
    source = merged.get("source", "main")
    window = merged.get("window", DEFAULT_WINDOW)
    normalisation = merged.get("normalisation", DEFAULT_NORMALISATION)
    targets = _as_tuple(merged.get("targets", ()), f"{where}.targets")
    if not targets or set(targets) - set(evaluation_io.TARGETS):
        raise ValueError(f"{where}: targets {list(targets)} must be a non-empty subset of {evaluation_io.TARGETS}")
    levels = _check_levels(_as_tuple(merged.get("levels", scoring.LEVELS), f"{where}.levels"), where)
    metrics = _check_metrics(_as_tuple(merged.get("metrics", ("mae",)), f"{where}.metrics"), where)
    methods = _as_tuple(merged.get("interval_methods", intervals.METHODS), f"{where}.interval_methods")
    unknown_methods = sorted(set(methods) - set(intervals.ALL_METHODS))
    if not methods or unknown_methods:
        raise ValueError(f"{where}: interval_methods {list(methods)} must be a non-empty subset of "
                         f"{list(intervals.ALL_METHODS)}")

    selectors: dict[str, Selector] = {}

    def add_selector(label: str, **fields) -> None:
        if label in selectors:
            raise ValueError(f"{where}: selector label {label!r} is defined twice")
        selectors[label] = Selector(label=label, **fields)

    grid = merged.get("selector_grid")
    if grid:
        _check_keys(grid, GRID_KEYS, f"{where}.selector_grid")
        grid_seeds = _optional_seeds(grid, None, f"{where}.selector_grid")
        for arm in _as_tuple(grid.get("arms", ()), f"{where}.selector_grid.arms"):
            for tier in _as_tuple(grid.get("tiers", ()), f"{where}.selector_grid.tiers"):
                add_selector(_label(arm, tier), source=grid.get("source", source), arm=arm, tier=tier,
                             window=grid.get("window", window), normalisation=grid.get("normalisation", normalisation),
                             seeds=grid_seeds)
    for label, entry in (merged.get("selectors") or {}).items():
        _check_keys(entry, SELECTOR_KEYS, f"{where}.selectors.{label}")
        if "arm" not in entry or "tier" not in entry:
            raise ValueError(f"{where}.selectors.{label}: arm and tier are required")
        if entry.get("seed_invariant") and "seeds" in entry:
            raise ValueError(f"{where}.selectors.{label}: seed_invariant and seeds exclude each other; a seed filter "
                             f"would hide the extra seeds the invariance check must see")
        add_selector(label, source=entry.get("source", source), arm=entry["arm"], tier=entry["tier"],
                     window=entry.get("window", window), normalisation=entry.get("normalisation", normalisation),
                     seeds=_optional_seeds(entry, None, f"{where}.selectors.{label}"),
                     seed_invariant=_optional_flag(entry, "seed_invariant", f"{where}.selectors.{label}"))
    if not selectors:
        raise ValueError(f"{where}: no selectors")

    composites: dict[str, Composite] = {}
    for label, entry in (merged.get("composites") or {}).items():
        _check_keys(entry, {"tier", "lead_days"}, f"{where}.composites.{label}")
        if label in selectors:
            raise ValueError(f"{where}: composite label {label!r} is also a selector label")
        if "lead_days" not in entry:
            raise ValueError(f"{where}.composites.{label}: lead_days is required")
        lead_days = {int(day): part for day, part in dict(entry["lead_days"]).items()}
        if set(lead_days) - set(scoring.LEAD_DAYS) or not lead_days:
            raise ValueError(f"{where}.composites.{label}: lead_days {sorted(lead_days)} must lie in "
                             f"{list(scoring.LEAD_DAYS)}")
        unknown = sorted(set(lead_days.values()) - set(selectors))
        if unknown:
            raise ValueError(f"{where}.composites.{label}: parts {unknown} are not selectors")
        composites[label] = Composite(label, entry["tier"], lead_days)

    contrasts: list[Contrast] = []
    for entry in merged.get("contrasts") or []:
        _check_keys(entry, CONTRAST_KEYS, f"{where}.contrasts")
        contrasts.append(Contrast(
            entry["name"], entry["a"], entry["b"],
            _check_levels(_as_tuple(entry["levels"], where), where) if "levels" in entry else levels,
            _check_metrics(_as_tuple(entry["metrics"], where), where) if "metrics" in entry else metrics,
            bool(entry.get("by_quarter", False)), role=str(entry.get("role", ""))))
    for key, entry in (merged.get("contrast_templates") or {}).items():
        contrasts.extend(_expand_template(key, entry, levels, metrics, f"{where}.contrast_templates.{key}"))

    names = [contrast.name for contrast in contrasts]
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise ValueError(f"{where}: contrast names {duplicated} are defined twice")
    known = set(selectors) | set(composites)
    for contrast in contrasts:
        unknown = sorted({contrast.a, contrast.b} - known)
        if unknown:
            raise ValueError(f"{where}: contrast {contrast.name!r} refers to unknown labels {unknown}; "
                             f"known: {sorted(known)}")

    checks = []
    for entry in merged.get("identity_checks") or []:
        _check_keys(entry, {"a", "b", "targets", "expect_identical"}, f"{where}.identity_checks")
        unknown = sorted({entry["a"], entry["b"]} - set(selectors))
        if unknown:
            raise ValueError(f"{where}: identity check refers to unknown selectors {unknown}")
        check_targets = tuple(entry.get("targets", targets))
        if set(check_targets) - set(targets):
            raise ValueError(f"{where}: identity check targets {list(check_targets)} not in the family targets")
        checks.append(IdentityCheck(entry["a"], entry["b"], check_targets, bool(entry["expect_identical"])))

    recovered = merged.get("recovered_share")
    if recovered is not None:
        _check_keys(recovered, RECOVERED_SHARE_KEYS, f"{where}.recovered_share")
        for key in ("gap", "recovery"):
            if recovered[key] not in names:
                raise ValueError(f"{where}: recovered_share.{key} {recovered[key]!r} is not a contrast")
    outcome = merged.get("outcome")
    if outcome is not None:
        _check_outcome(outcome, names, targets, where)
    outcomes, band = merged.get("outcomes"), merged.get("band")
    tiers = {label: selectors[label].tier for label in selectors} | {label: composites[label].tier
                                                                      for label in composites}
    if outcomes is not None or band is not None:
        outcomes = _check_outcomes(outcomes, band, contrasts, targets, tiers, where,
                                   {label for label, selector in selectors.items() if selector.seed_invariant})

    return Family(name=name, description=str(merged.get("description", "")), targets=targets,
                  selectors=selectors, composites=composites, contrasts=contrasts,
                  common_start=str(merged.get("common_start", "none")), interval_methods=methods,
                  n_resamples=int(merged.get("n_resamples", 2000)),
                  seed=int(merged.get("seed", inference.BOOTSTRAP_SEED)), identity_checks=checks,
                  recovered_share=recovered, outcome=outcome,
                  require_same_device=bool(merged.get("require_same_device", False)),
                  outcomes=outcomes, band=None if band is None else dict(band))


def _check_outcomes(outcomes, band, contrasts: list[Contrast], targets: tuple, tiers: dict, where: str,
                    references: frozenset | set = frozenset()) -> list[dict]:
    """The list of primary readings of a family and its band; every entry names an existing contrast row.

    The tier of an entry is the tier of both sides of its contrast, except that a side in `references` (a
    seed-invariant selector, e.g. the weather-free weekly naive that exists at one tier only) may sit at the other
    tier."""
    if outcomes is None or band is None:
        raise ValueError(f"{where}: `outcomes` and `band` belong together; one of them is missing")
    if isinstance(outcomes, (str, bytes, dict)) or not hasattr(outcomes, "__iter__") or not len(outcomes):
        raise ValueError(f"{where}.outcomes must be a non-empty list of mappings, got {outcomes!r}")
    if not isinstance(band, dict):
        raise ValueError(f"{where}.band must be a mapping, got {band!r}")
    _check_keys(band, BAND_KEYS, f"{where}.band")
    if band.get("kind") != BAND_KIND or band.get("fallback") != BAND_FALLBACK:
        raise ValueError(f"{where}.band: kind must be {BAND_KIND!r} and fallback {BAND_FALLBACK!r}, got {band!r}")
    by_name = {contrast.name: contrast for contrast in contrasts}
    checked, seen = [], set()
    for position, entry in enumerate(outcomes):
        here = f"{where}.outcomes[{position}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{here} must be a mapping, got {entry!r}")
        _check_keys(entry, OUTCOME_ENTRY_KEYS, here)
        missing = sorted(OUTCOME_ENTRY_KEYS - set(entry))
        if missing:
            raise ValueError(f"{here}: keys {missing} are required")
        entry = dict(entry, level=str(entry["level"]))
        if entry["contrast"] not in by_name:
            raise ValueError(f"{here}: contrast {entry['contrast']!r} is not a contrast of the family")
        contrast = by_name[entry["contrast"]]
        if entry["target"] not in targets:
            raise ValueError(f"{here}: target {entry['target']!r} is not a target of the family {list(targets)}")
        if entry["level"] not in contrast.levels or entry["metric"] not in contrast.metrics:
            raise ValueError(f"{here}: level {entry['level']!r} and metric {entry['metric']!r} are not both rows of "
                             f"contrast {contrast.name!r} (levels {list(contrast.levels)}, metrics "
                             f"{list(contrast.metrics)})")
        mixed = {label for label in (contrast.a, contrast.b) if tiers[label] != entry["tier"]}
        if mixed - set(references) or entry["tier"] not in {tiers[contrast.a], tiers[contrast.b]}:
            raise ValueError(f"{here}: tier {entry['tier']!r} differs from the tiers of contrast {contrast.name!r} "
                             f"({tiers[contrast.a]!r} and {tiers[contrast.b]!r})")
        key = (entry["contrast"], entry["target"], entry["level"], entry["metric"])
        if key in seen:
            raise ValueError(f"{here}: the reading {key} is listed twice")
        seen.add(key)
        checked.append(entry)
    return checked


def _check_outcome(outcome: dict, contrast_names: list[str], targets: tuple, where: str) -> None:
    _check_keys(outcome, OUTCOME_KEYS, f"{where}.outcome")
    for section, allowed in (("precondition", PRECONDITION_KEYS), ("success", SUCCESS_KEYS),
                             ("harmful", HARMFUL_KEYS)):
        _check_keys(outcome.get(section) or {}, allowed, f"{where}.outcome.{section}")
    for key in ("effect", "gap"):
        if outcome.get(key) not in contrast_names:
            raise ValueError(f"{where}: outcome.{key} {outcome.get(key)!r} is not a contrast")
    if "target" not in outcome and len(targets) != 1:
        raise ValueError(f"{where}: outcome.target is required for a family with several targets")
    if "success" not in outcome:
        raise ValueError(f"{where}: outcome.success is required")


def load_families(path) -> tuple[dict[str, Family], dict]:
    """(families by name, {"sources": ..., "community_sets": ...}); selector grids and contrast
    templates are expanded, labels and contrast names checked for uniqueness and existence.

    Args:
        path: a families YAML with `version`, `sources`, `community_sets`, `defaults` and `families`.

    Returns:
        The families by name, and a dict with `sources` (name -> predictions directory, possibly a placeholder such
        as `outputs/predictions/<grid_hash>`) and `community_sets` (name -> community ids, or per target).

    Raises:
        ValueError: an unsupported `version`, a family that uses an undeclared source, or an invalid spec.
    """
    raw = yaml.safe_load(pathlib.Path(path).read_text())
    if raw.get("version") != SUPPORTED_VERSION:
        raise ValueError(f"{path}: version {raw.get('version')!r}, expected {SUPPORTED_VERSION}")
    defaults = dict(raw.get("defaults") or {})
    sources = dict(raw.get("sources") or {})
    families = {name: _expand_family(name, spec, defaults) for name, spec in (raw.get("families") or {}).items()}
    for family in families.values():
        unknown = sorted({selector.source for selector in family.selectors.values()} - set(sources))
        if unknown:
            raise ValueError(f"family {family.name}: sources {unknown} are not declared under `sources`")
    community_sets = {name: _check_community_set(name, members)
                      for name, members in (raw.get("community_sets") or {}).items()}
    return families, dict(sources=sources, community_sets=community_sets)


def _check_community_list(where: str, ids) -> list[int]:
    if not isinstance(ids, list) or not ids or not all(isinstance(community, int) and not isinstance(community, bool)
                                                       for community in ids):
        raise ValueError(f"{where} must be a non-empty list of community ids, got {ids!r}")
    return list(ids)


def _check_community_set(name: str, members) -> list[int] | dict[str, list[int]]:
    """A set is a list of community ids (the same for every target) or a mapping target -> list of community ids"""
    where = f"community_sets.{name}"
    if isinstance(members, dict):
        if not members or not all(isinstance(target, str) for target in members):
            raise ValueError(f"{where} must map target names to community id lists, got {members!r}")
        return {target: _check_community_list(f"{where}.{target}", ids) for target, ids in members.items()}
    return _check_community_list(where, members)


def _read_index(grid_dir: pathlib.Path) -> pd.DataFrame:
    path = grid_dir / CELL_INDEX_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; the selectors read through the cell index")
    return pd.read_csv(path)


def _selector_rows(index: pd.DataFrame, selector: Selector, target: str, communities: list[int],
                   grid_dir: pathlib.Path) -> pd.DataFrame:
    unknown = sorted(set(communities) - set(index.community_id.unique()))
    if unknown:
        raise evaluation_io.CommunityCoverageError(
            f"selector {selector.label}, {target}: communities {unknown} are not in the cell index of {grid_dir}")
    rows = evaluation_io.filter_index(index, communities, [selector.arm], [selector.tier], [selector.window],
                                      [selector.normalisation], targets=[target])
    own = rows[(rows.tier == selector.tier) & (rows.arm == selector.arm)]
    missing = sorted(set(communities) - set(own.community_id))
    if missing:
        raise evaluation_io.CommunityCoverageError(
            f"selector {selector.label} ({selector.arm}, tier {selector.tier}, window {selector.window}, "
            f"{selector.normalisation}) has no {target} cell for communities {missing} in {grid_dir}")
    return rows


def _cell_devices(grid_dir: pathlib.Path, rows: pd.DataFrame) -> list[str]:
    devices = set()
    for row in rows[rows.status == evaluation_io.RUN_STATUS].itertuples():
        path = evaluation_io._resolve_table(grid_dir, row.path)
        if DEVICE_COLUMN not in pq.read_schema(path).names:
            devices.add(UNKNOWN_DEVICE)
            continue
        values = pq.read_table(path, columns=[DEVICE_COLUMN]).column(DEVICE_COLUMN).to_pandas()
        devices.update(UNKNOWN_DEVICE if pd.isna(value) else str(value) for value in values.unique())
    return sorted(devices)


def read_family_statistics(family: Family, sources: dict[str, pathlib.Path],
                           communities_by_target: dict[str, list[int]],
                           frame_filter=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Origin statistics of every selector cell, `arm` replaced by the selector label.

    Per selector and target only the index rows of its arm, tier, window and normalisation are read.
    A community without such a cell raises `CommunityCoverageError`; nothing is scored half-read.
    The read log holds one row per (selector, target) with the cell counts and the devices recorded
    in the tables. `frame_filter` is handed to `evaluation_io.read_indexed_statistics` (the night-mask measurement).

    Args:
        family: the family whose selectors are read.
        sources: source name -> grid-hash directory holding `cell_index.csv`.
        communities_by_target: target -> community ids to read.
        frame_filter: optional row filter applied to each prediction table before its statistics are built.

    Returns:
        The origin statistics (`scoring.origin_statistics` columns, `arm` = selector label, plus the source columns)
        and the read log.
    """
    indexes: dict[str, pd.DataFrame] = {}
    parts, log = [], []
    seeded = any(selector.seeds is not None or selector.seed_invariant for selector in family.selectors.values())
    for selector in family.selectors.values():
        grid_dir = pathlib.Path(sources[selector.source])
        if selector.source not in indexes:
            indexes[selector.source] = _read_index(grid_dir)
        for target in family.targets:
            communities = list(communities_by_target[target])
            rows = _selector_rows(indexes[selector.source], selector, target, communities, grid_dir)
            statistics = evaluation_io.read_indexed_statistics(grid_dir, rows, frame_filter)
            statistics = statistics[statistics.tier == selector.tier]
            unread = sorted(set(communities) - set(statistics.community_id))
            if unread:
                raise evaluation_io.CommunityCoverageError(
                    f"selector {selector.label}, {target}: the tables of communities {unread} hold no scorable "
                    f"hour")
            seed_columns = {}
            if seeded:
                statistics, dropped = _restrict_to_seeds(statistics, selector, target, communities)
                seed_columns = dict(seeds=" ".join(map(str, selector.seeds or ())), n_seed_rows_dropped=dropped)
            statistics = statistics.rename(columns={"arm": SOURCE_ARM_COLUMN}).assign(
                arm=selector.label, **{SOURCE_COLUMN: selector.source})
            parts.append(statistics)
            log.append(dict(selector=selector.label, source=selector.source, target=target,
                            n_communities=len(communities), n_index_rows=int(len(rows)),
                            n_run_cells=int((rows.status == evaluation_io.RUN_STATUS).sum()),
                            n_alias_cells=int((rows.status == evaluation_io.ALIAS_STATUS).sum()),
                            n_statistic_rows=int(len(statistics)),
                            aliased=bool(statistics[scoring.ALIAS_COLUMN].any()),
                            devices="|".join(_cell_devices(grid_dir, rows)), **seed_columns))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(log)


def _restrict_to_seeds(statistics: pd.DataFrame, selector: Selector, target: str,
                       communities: list[int]) -> tuple[pd.DataFrame, int]:
    """Rows of the declared seeds and the number of rows left out; a declared seed a community lacks is refused,
    and so is a seed-invariant selector whose tables hold more than one seed in a community"""
    if selector.seed_invariant:
        _check_single_seed(statistics, selector, target)
    if selector.seeds is None:
        return statistics, 0
    kept = statistics[statistics.seed.isin(selector.seeds)]
    _check_seed_origin_sets(kept, selector, target)
    present = kept.groupby("community_id", observed=True).seed.agg(lambda values: {int(value) for value in values})
    short = {int(community): sorted(set(selector.seeds) - present.get(community, set())) for community in communities
             if set(selector.seeds) - present.get(community, set())}
    if short:
        raise SeedSetMismatchError(f"selector {selector.label}, {target}: declared seeds {list(selector.seeds)} are "
                                   f"missing in the tables of communities {short}")
    return kept, int(len(statistics) - len(kept))


def _check_seed_origin_sets(statistics: pd.DataFrame, selector: Selector, target: str) -> None:
    """Refuse a selector whose declared seeds cover different origins in a community: the seed mean would be
    taken over different samples"""
    origins = statistics.groupby(["community_id", "seed"], observed=True).origin.agg(frozenset)
    differing = {}
    for community, per_seed in origins.groupby(level="community_id"):
        if per_seed.nunique() > 1:
            sets = per_seed.droplevel("community_id")
            union = frozenset().union(*sets)
            differing[int(community)] = {int(seed): len(union - found) for seed, found in sets.items()
                                         if found != union}
    if differing:
        raise SeedSetMismatchError(f"selector {selector.label}, {target}: the declared seeds {list(selector.seeds)} "
                                   f"cover different origins in communities {differing} (community: seed: origins "
                                   f"missing against the union of the seeds)")


def _check_single_seed(statistics: pd.DataFrame, selector: Selector, target: str) -> None:
    counts = statistics.groupby("community_id", observed=True).seed.nunique()
    several = sorted(int(community) for community in counts[counts > 1].index)
    if several:
        raise SeedSetMismatchError(f"selector {selector.label}, {target}: declared seed_invariant, but the tables of "
                                   f"communities {several} hold more than one seed")


def devices_by_label(read_log: pd.DataFrame, family: Family) -> dict[str, frozenset]:
    """Devices recorded per selector label in the read log; a composite gets the union of its parts"""
    devices: dict[str, frozenset] = {}
    for label in family.selectors:
        found = set()
        for value in read_log.loc[read_log.selector == label, "devices"]:
            found.update(part for part in str(value).split("|") if part)
        devices[label] = frozenset(found)
    for label, composite in family.composites.items():
        devices[label] = frozenset().union(*(devices[part] for part in composite.parts()))
    return devices


def build_composite(stats: pd.DataFrame, composite: Composite) -> pd.DataFrame:
    """Rows of each part at its lead days, relabelled to the composite label and tier.

    An origin enters when every part covers it. An origin a part failed at, at any lead day, is
    marked failed on all composite rows of that origin, so it leaves every contrast the composite
    takes part in (a failure of the lead-day-3 model must not survive in the lead-day-1 rows).
    """
    keys = ["community_id", "target", "seed", "origin"]
    labels = sorted(composite.parts())
    per_label = {label: stats[stats.arm == label].groupby(keys, observed=True)[scoring.FAILED_HOURS_COLUMN].max()
                 for label in labels}
    covered = None
    for flags in per_label.values():
        covered = flags.index if covered is None else covered.intersection(flags.index)
    failed = pd.concat([flags[flags > 0] for flags in per_label.values()]).index.unique().intersection(covered)
    pieces = []
    for day, label in sorted(composite.lead_days.items()):
        piece = stats[(stats.arm == label) & (stats.lead_day == day)]
        piece = piece[pd.MultiIndex.from_frame(piece[keys]).isin(covered)]
        marked = pd.MultiIndex.from_frame(piece[keys]).isin(failed)
        piece = piece.assign(arm=composite.label, tier=composite.tier, **{
            scoring.ALIAS_COLUMN: False, SOURCE_COLUMN: composite.label, SOURCE_ARM_COLUMN: composite.label})
        piece[scoring.FAILED_HOURS_COLUMN] = np.where(marked, np.maximum(piece[scoring.FAILED_HOURS_COLUMN], 1),
                                                      piece[scoring.FAILED_HOURS_COLUMN])
        pieces.append(piece)
    built = pd.concat(pieces, ignore_index=True)
    for column in ("window", scoring.NORMALISATION_COLUMN):
        if column in built.columns and (
                built.groupby(["community_id", "target", "seed"], observed=True)[column].nunique().max() > 1):
            raise ValueError(f"composite {composite.label}: its parts differ in {column}")
    keys_sorted = scoring.cell_keys(built) + ["origin", "lead_day"]
    return built.sort_values(keys_sorted, kind="stable").reset_index(drop=True)


def _contrast_inputs(target: str, scores_by_target: dict, samples_by_target: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scores, sample) a contrast is read on: those of its target"""
    return scores_by_target.get(target, pd.DataFrame()), samples_by_target.get(target, pd.DataFrame())


def with_composites(stats: pd.DataFrame, family: Family) -> pd.DataFrame:
    """`stats` plus the rows of every composite of the family (`build_composite`)"""
    if not family.composites:
        return stats
    return pd.concat([stats, *(build_composite(stats, composite) for composite in family.composites.values())],
                     ignore_index=True)


def restrict_to_start(stats: pd.DataFrame, start) -> pd.DataFrame:
    """Rows whose `origin` (UTC) is at or after `start`; None keeps all"""
    return stats if start is None else stats[stats.origin >= start].reset_index(drop=True)


def failed_shares_from_statistics(stats: pd.DataFrame) -> pd.DataFrame:
    """Per (label, target): the 5 % failed-cell rule, per variant, pooled over the weather tiers.

    A variant is (target, source directory, source arm, window, normalisation). `scoring.failed_cell_shares`
    runs on the failed flag per (cell, origin) with the arm replaced by the variant key, so the share is
    that of failed cells per variant over both tiers (and communities and seeds). Windows and
    normalisations are not pooled. Every label of a variant carries the variant's share and leaves with it.
    A composite label `name@tier` (source = source arm = label) pools under `name`, so its two tiers form one
    variant.
    """
    columns = ["label", "target", "window", "normalisation", "n_cells", "n_failed", "failed_share", "n_origins",
               "n_failed_origins", "failed_origin_share", "excluded"]
    if stats.empty:
        return pd.DataFrame(columns=columns)
    variant = [key for key in ("window", scoring.NORMALISATION_COLUMN) if key in stats.columns]
    cell = [key for key in scoring.cell_keys(stats) if key not in (scoring.ALIAS_COLUMN, "arm")]
    source, source_arm, arm = (stats[column].astype(str) for column in (SOURCE_COLUMN, SOURCE_ARM_COLUMN, "arm"))
    suffix = LABEL_SEPARATOR + stats["tier"].astype(str)
    composite = (source == arm) & (source_arm == arm) & pd.Series([label.endswith(tail) for label, tail in zip(arm, suffix)], index=stats.index)
    without_tier = pd.Series([label[:-len(tail)] for label, tail in zip(arm, suffix)], index=stats.index)
    pool = source.where(~composite, without_tier) + LABEL_SEPARATOR + source_arm.where(~composite, without_tier)
    for key in variant:
        pool = pool + LABEL_SEPARATOR + stats[key].astype(str)
    flagged = stats.assign(**{scoring.FAILED_COLUMN: stats[scoring.FAILED_HOURS_COLUMN] > 0, POOL_COLUMN: pool})
    origins = (flagged.groupby(cell + ["arm", POOL_COLUMN, "origin"], observed=True)[scoring.FAILED_COLUMN]
               .max().reset_index())
    pooled = scoring.failed_cell_shares(origins.assign(arm=origins[POOL_COLUMN]).drop(columns=POOL_COLUMN))
    labels = (flagged[["arm", POOL_COLUMN, "target"] + variant].drop_duplicates()
              .rename(columns={"arm": "label", POOL_COLUMN: "arm"}))
    shares = labels.merge(pooled, on=["target", "arm"], how="left")
    for key in ("window", scoring.NORMALISATION_COLUMN):
        if key not in shares.columns:
            shares[key] = ""
    shares["excluded"] = shares.failed_share > scoring.MAX_FAILED_CELL_SHARE
    return shares[columns].sort_values(["label", "target"], kind="stable").reset_index(drop=True)


def excluded_labels(shares: pd.DataFrame, family: Family, target: str) -> list[str]:
    """Labels above the 5 % rule on `target`; a lead-day composite leaves with any of its parts"""
    leaving = set(shares.loc[(shares.target == target) & shares.excluded, "label"])
    for label, composite in family.composites.items():
        if leaving & set(composite.parts()):
            leaving.add(label)
    for label in sorted(leaving):
        LOGGER.warning("%s leaves family %s on %s: more than %.0f %% failed cells", label, family.name, target,
                       100 * scoring.MAX_FAILED_CELL_SHARE)
    return sorted(leaving)


def family_sample(stats: pd.DataFrame, labels: list[str], target: str) -> tuple[pd.DataFrame, dict]:
    """The statistics of `labels` on the (community, origin) keys all of them cover and none failed at.

    Returns:
        The sample rows, and a report dict with the key counts (`keys_total`, `uncovered_keys`, `failed_keys`,
        `kept_keys`) and the communities in, kept and lost.
    """
    keys = ["community_id", "target", "origin"]
    frame = stats[(stats.target == target) & stats.arm.isin(labels)]
    report = dict(target=target, labels=" ".join(labels), n_labels=len(labels))
    if frame.empty or not labels:
        return frame.iloc[0:0], dict(report, keys_total=0, uncovered_keys=0, failed_keys=0, kept_keys=0,
                                     communities_in=0, communities_kept=0, communities_lost="")
    coverage = (frame[keys + ["arm"]].drop_duplicates().groupby(keys, observed=True).size().rename("n")
                .reset_index())
    # intersection: a key is covered only when every label of the family produced it
    covered = coverage[coverage.n == len(labels)]
    total = len(coverage)
    sample, _ = scoring.common_sample_across_levels(frame, "arm", labels, keys=keys)
    kept = sample[keys].drop_duplicates()
    lost = sorted(set(frame.community_id) - set(sample.community_id))
    report.update(keys_total=total, uncovered_keys=total - len(covered), failed_keys=len(covered) - len(kept),
                  kept_keys=len(kept), communities_in=int(frame.community_id.nunique()),
                  communities_kept=int(sample.community_id.nunique()), communities_lost=" ".join(map(str, lost)))
    return sample, report


def family_scores(sample: pd.DataFrame, denominators: pd.DataFrame, admitted: pd.DataFrame) -> pd.DataFrame:
    """Seed-mean pooled scores of the floor-passing communities, as `evaluate_benchmark` scores a family"""
    if sample.empty:
        return pd.DataFrame()
    return scoring_io.reportable_subset(scoring.seed_mean(scoring.pool_scores(sample, denominators)),
                                             admitted, denominators)


def _paired_d(scores: pd.DataFrame, target: str, level: str, metric: str, label_a: str,
              label_b: str) -> pd.Series:
    if scores.empty:
        return pd.Series(dtype=float)
    cells = scores[(scores.target == target) & (scores.lead_day == level) & scores.arm.isin([label_a, label_b])]
    by_community = inference.unique_pivot(scoring.drop_degenerate_communities(cells, metric), "community_id", "arm",
                                          metric)
    if label_a not in by_community.columns or label_b not in by_community.columns:
        return pd.Series(dtype=float)
    paired = by_community[[label_a, label_b]].dropna()
    return (np.log(paired[label_a]) - np.log(paired[label_b])).rename("d")


def _is_alias_pair(family: Family, contrast: Contrast, aliased: set[str]) -> bool:
    """One side an alias of the other: same source, arm, window and normalisation, different tier"""
    if contrast.a not in family.selectors or contrast.b not in family.selectors:
        return False
    first, second = family.selectors[contrast.a], family.selectors[contrast.b]
    same_cell = (first.source, first.arm, first.window, first.normalisation) == (
        second.source, second.arm, second.window, second.normalisation)
    return same_cell and first.tier != second.tier and bool({contrast.a, contrast.b} & aliased)


def _declares_seeds(family: Family, label: str) -> bool:
    parts = family.composites[label].parts() if label in family.composites else [label]
    return any(family.selectors[part].seeds is not None for part in parts)


def _is_seed_invariant(family: Family, label: str) -> bool:
    parts = family.composites[label].parts() if label in family.composites else [label]
    return all(family.selectors[part].seed_invariant for part in parts)


def _check_seed_sets(sample: pd.DataFrame, family: Family, contrast: Contrast, target: str) -> None:
    """Refuse a contrast whose sides carry different seed sets in a community, when a side declares seeds.

    A seed-invariant side (one seed per community, checked on read) is compared with any seed set of the other.
    """
    if sample.empty or not (_declares_seeds(family, contrast.a) or _declares_seeds(family, contrast.b)):
        return
    if _is_seed_invariant(family, contrast.a) or _is_seed_invariant(family, contrast.b):
        return
    sets = {label: sample[sample.arm == label].groupby("community_id", observed=True).seed.agg(
        lambda values: frozenset(int(value) for value in values)) for label in (contrast.a, contrast.b)}
    shared = sets[contrast.a].index.intersection(sets[contrast.b].index)
    differing = {int(community): (sorted(sets[contrast.a][community]), sorted(sets[contrast.b][community]))
                 for community in shared
                 if sets[contrast.a][community] != sets[contrast.b][community]}
    if differing:
        raise SeedSetMismatchError(
            f"family {family.name}, contrast {contrast.name}, {target}: the sides {contrast.a} and {contrast.b} "
            f"carry different seed sets in communities {differing} (community: seeds of a, seeds of b)")


def estimate_contrasts(scores_by_target: dict[str, pd.DataFrame], samples_by_target: dict[str, pd.DataFrame],
                       family: Family, block_ids, excluded_by_target: dict[str, list[str]] | None = None,
                       devices: dict[str, frozenset] | None = None) -> pd.DataFrame:
    """One row per (contrast, target, level, metric).

    `d` is log(metric_a) - log(metric_b) over the communities scored on both sides; the point
    estimate, spread and same-sign count come from `inference.estimate`, the intervals from
    `intervals.interval_columns`. A side that left the family (5 % rule), an alias pair or an empty
    contrast reads `not_applicable` with the reason. `n_a_lower` counts the communities with d < 0
    directly. `devices_a/b` list the devices recorded in the tables; `device_mismatch` flags a
    contrast whose sides differ (an error when the family says `require_same_device`).
    """
    excluded_by_target = excluded_by_target or {}
    devices = devices or {}
    rows, specs, week_sums = [], [], {}
    for contrast in family.contrasts:
        devices_a, devices_b = devices.get(contrast.a, frozenset()), devices.get(contrast.b, frozenset())
        mismatch = devices_a != devices_b
        if mismatch and family.require_same_device:
            raise DeviceMismatchError(f"family {family.name}, contrast {contrast.name}: {contrast.a} ran on "
                                      f"{sorted(devices_a)}, {contrast.b} on {sorted(devices_b)}")
        for target in family.targets:
            scores, sample = _contrast_inputs(target, scores_by_target, samples_by_target)
            leaving = excluded_by_target.get(target, [])
            aliased = set(sample.loc[sample[scoring.ALIAS_COLUMN].fillna(False).astype(bool), "arm"]) \
                if len(sample) and scoring.ALIAS_COLUMN in sample.columns else set()
            seeds_checked = False
            for level in contrast.levels:
                for metric in contrast.metrics:
                    row = dict(family=family.name, contrast=contrast.name, kind=contrast.kind, arm=contrast.arm,
                               **({"role": contrast.role_on(target)} if contrast.role or contrast.identity_targets
                                  else {}), target=target, lead_day=level, metric=metric, a=contrast.a, b=contrast.b,
                               tier_a=family.tier_of(contrast.a), tier_b=family.tier_of(contrast.b),
                               devices_a="|".join(sorted(devices_a)), devices_b="|".join(sorted(devices_b)),
                               device_mismatch=mismatch)
                    gone = [label for label in (contrast.a, contrast.b) if label in leaving]
                    if gone:
                        rows.append(dict(row, n_communities=0, not_applicable=True,
                                         reason=f"5 % rule: {', '.join(gone)} above "
                                                f"{100 * scoring.MAX_FAILED_CELL_SHARE:.0f} % failed cells"))
                        continue
                    if _is_alias_pair(family, contrast, aliased):
                        rows.append(dict(row, n_communities=0, not_applicable=True, reason=ALIAS_REASON))
                        continue
                    if not seeds_checked:
                        _check_seed_sets(sample, family, contrast, target)
                        seeds_checked = True
                    d = _paired_d(scores, target, level, metric, contrast.a, contrast.b)
                    if len(d) == 0:
                        reason = ("no origin is covered by every selector of the family" if sample.empty
                                  else "no community is scored on both sides")
                        rows.append(dict(row, n_communities=0, not_applicable=True, reason=reason))
                        continue
                    scope_key = target
                    if scope_key not in week_sums:
                        week_sums[scope_key] = intervals.WeekSums(sample)
                    rows.append(dict(row, not_applicable=False, reason=None,
                                     n_a_lower=int((d < 0).sum()), **inference.estimate(d, block_ids, family.seed)))
                    specs.append(intervals.ContrastSpec(
                        dict(contrast=contrast.name, target=target, lead_day=level, metric=metric), scope_key, d,
                        (contrast.a, family.tier_of(contrast.a)), (contrast.b, family.tier_of(contrast.b)),
                        level, level, metric))
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return intervals.interval_columns(table, specs, block_ids, family.interval_methods, family.n_resamples,
                                      family.seed, week_sums)


def recovered_share(scores_by_target: dict[str, pd.DataFrame], samples_by_target: dict[str, pd.DataFrame],
                    family: Family, block_ids, estimates: pd.DataFrame) -> pd.DataFrame:
    """x = M / G with G = mean d(gap) and M = -mean d(recovery), per target, on the communities both contrasts score.

    The interval is the percentile interval of x over the two-way resamples, taken from the draws of
    the gap and of the recovery contrast at the same seed and sample (`return_means=True`, so the
    block and week draws are identical). Resamples with a gap mean <= 0 have no share and are left
    out of the interval; their share is `share_resamples_gap_le_0`, and the interval is NaN when it
    exceeds 0.025.
    """
    spec = family.recovered_share
    if spec is None:
        return pd.DataFrame()
    level, metric = str(spec["level"]), spec["metric"]
    gap, recovery = family.contrast(spec["gap"]), family.contrast(spec["recovery"])
    rows = []
    for target in family.targets:
        row = dict(target=target, lead_day=level, metric=metric, gap=gap.name, recovery=recovery.name,
                   n_communities=0, mean_log_gap=np.nan, mean_log_recovery=np.nan, share=np.nan, ci_low=np.nan,
                   ci_high=np.nan, share_resamples_gap_le_0=np.nan, n_resamples_used=0, interval_defined=False,
                   reason=None)
        applicable = [not estimates[(estimates.contrast == contrast.name) & (estimates.target == target)
                                    & (estimates.lead_day == level) & (estimates.metric == metric)
                                    ].not_applicable.fillna(True).any()
                      for contrast in (gap, recovery)]
        if not all(applicable):
            rows.append(dict(row, reason="a contrast of the share is not applicable"))
            continue
        scores, sample = scores_by_target[target], samples_by_target[target]
        d_gap = _paired_d(scores, target, level, metric, gap.a, gap.b)
        d_recovery = _paired_d(scores, target, level, metric, recovery.a, recovery.b)
        communities = d_gap.index.intersection(d_recovery.index)
        d_gap, d_recovery = d_gap.loc[communities], d_recovery.loc[communities]
        mean_gap, mean_recovery = float(d_gap.mean()), float(d_recovery.mean())
        blocks = inference._blocks_for(d_gap, block_ids)
        _, block_index = np.unique(blocks, return_inverse=True)
        sums = intervals.WeekSums(sample)
        days = intervals.level_days(level)
        draws = {}
        for name, contrast in (("gap", gap), ("recovery", recovery)):
            result = intervals.two_way_interval_log(
                sums.side(communities, (contrast.a, family.tier_of(contrast.a)), metric),
                sums.side(communities, (contrast.b, family.tier_of(contrast.b)), metric), block_index, days, days,
                family.n_resamples, family.seed, metric=metric, return_means=True)
            draws[name] = result["means"]
        both = np.isfinite(draws["gap"]) & np.isfinite(draws["recovery"])
        gap_le_zero = float(np.mean(draws["gap"][both] <= 0)) if both.any() else np.nan
        usable = both & (draws["gap"] > 0)
        share_draws = -draws["recovery"][usable] / draws["gap"][usable]
        defined = bool(len(share_draws)) and np.isfinite(gap_le_zero) and gap_le_zero <= 0.025
        low, high = (np.quantile(share_draws, [0.025, 0.975]) if defined else (np.nan, np.nan))
        rows.append(dict(row, n_communities=int(len(communities)), mean_log_gap=mean_gap,
                         mean_log_recovery=mean_recovery,
                         share=(-mean_recovery / mean_gap if mean_gap != 0 else np.nan),
                         ci_low=float(low), ci_high=float(high), share_resamples_gap_le_0=gap_le_zero,
                         n_resamples_used=int(usable.sum()), interval_defined=defined, reason=None))
    return pd.DataFrame(rows)


def evaluate_outcome(estimates: pd.DataFrame, recovered: pd.DataFrame, failed_shares: pd.DataFrame,
                     family: Family) -> pd.DataFrame:
    """The declared conditions with value, threshold and truth value, then the label.

    uninformative: the gap's two-way lower bound is not above its threshold, or a selector is above the
    failed-cell limit, or the effect interval is undefined. success: the effect's two-way upper bound
    is below its threshold. harmful: the effect's two-way lower bound is above its threshold. null:
    otherwise. The recovered share and the count of communities with a lower effect value are
    reported and never gate.
    """
    spec = family.outcome
    target = spec.get("target", family.targets[0])
    level, metric = str(spec["level"]), spec["metric"]

    def row_of(contrast_name: str) -> pd.Series:
        match = estimates[(estimates.contrast == contrast_name) & (estimates.target == target)
                          & (estimates.lead_day == level) & (estimates.metric == metric)]
        if len(match) != 1:
            raise ValueError(f"outcome of family {family.name}: contrast {contrast_name!r} has {len(match)} "
                             f"rows at target {target}, level {level}, metric {metric}")
        return match.iloc[0]

    effect, gap = row_of(spec["effect"]), row_of(spec["gap"])
    rows = []

    def condition(name: str, role: str, value, threshold, passed, **extra) -> bool:
        rows.append(dict(condition=name, role=role, value=value, threshold=threshold, passed=bool(passed), **extra))
        return bool(passed)

    def above(value, threshold) -> bool:
        return bool(pd.notna(value) and value > threshold)

    precondition = spec.get("precondition") or {}
    precondition_holds = True
    if "gap_ci_low_two_way_above" in precondition:
        value = gap.get("ci_low_two_way", np.nan)
        precondition_holds &= condition("gap_ci_low_two_way_above", "precondition", value,
                                        precondition["gap_ci_low_two_way_above"],
                                        above(value, precondition["gap_ci_low_two_way_above"]))
    if "max_failed_cell_share" in precondition:
        on_target = failed_shares[failed_shares.target == target]
        value = float(on_target.failed_share.max()) if len(on_target) else 0.0
        precondition_holds &= condition("max_failed_cell_share", "precondition", value,
                                        precondition["max_failed_cell_share"],
                                        value <= precondition["max_failed_cell_share"])
    success_threshold = spec["success"]["effect_ci_high_two_way_below"]
    effect_high = effect.get("ci_high_two_way", np.nan)
    success = condition("effect_ci_high_two_way_below", "success", effect_high, success_threshold,
                        pd.notna(effect_high) and effect_high < success_threshold)
    harmful = False
    if "harmful" in spec:
        harmful_threshold = spec["harmful"]["effect_ci_low_two_way_above"]
        effect_low = effect.get("ci_low_two_way", np.nan)
        harmful = condition("effect_ci_low_two_way_above", "harmful", effect_low, harmful_threshold,
                            above(effect_low, harmful_threshold))
    share = recovered[recovered.target == target] if len(recovered) else recovered
    condition("recovered_share", "report", float(share.share.iloc[0]) if len(share) else np.nan, np.nan, True)
    condition("n_communities_effect_below_reference", "report", float(effect.get("n_a_lower", np.nan)),
              float(effect.get("n_communities", np.nan)), True)
    interval_defined = pd.notna(effect_high) and pd.notna(effect.get("ci_low_two_way", np.nan))
    if not precondition_holds:
        label, reason = "uninformative", "precondition not met"
    elif not interval_defined:
        label, reason = "uninformative", "the two-way interval of the effect is undefined"
    elif success:
        label, reason = "success", ""
    elif harmful:
        label, reason = "harmful", ""
    else:
        label, reason = "null", ""
    table = pd.DataFrame(rows).assign(target=target, level=level, metric=metric)
    return table.assign(label=label, label_reason=reason)


def load_coverage_rule(path=None) -> dict:
    """{min_coverage_plus_mcse, mcse_z, min_reps} of the coverage rule. Without `path` the module constants,
    which equal the `coverage_rule` block of `config/journal_benchmark/tuning/tuning_rule.yaml`; with a path
    that block of the given rule file, every key required"""
    if path is None:
        return dict(min_coverage_plus_mcse=BAND_COVERAGE_FLOOR, mcse_z=BAND_COVERAGE_SIGMAS, min_reps=BAND_COVERAGE_MIN_REPS)
    block = (yaml.safe_load(pathlib.Path(path).read_text()) or {}).get("coverage_rule")
    if not isinstance(block, dict):
        raise ValueError(f"{path}: no `coverage_rule` mapping")
    missing = [key for key in COVERAGE_RULE_KEYS if key not in block]
    if missing:
        raise ValueError(f"{path}: coverage_rule lacks {missing}")
    return dict(min_coverage_plus_mcse=float(block["min_coverage_plus_mcse"]), mcse_z=float(block["mcse_z"]), min_reps=int(block["min_reps"]))


def band_coverage_rule_holds(coverage: float, mcse: float, n_reps: int, rule: dict | None = None) -> bool:
    """The coverage rule: the coverage was simulated with at least `min_reps`
    replications and the simulated coverage plus `mcse_z` Monte Carlo errors reaches `min_coverage_plus_mcse` (rule
    defaults: 2000, 1.96, 0.925). A larger MCSE makes the second condition easier, so a short simulation
    is refused by the first"""
    rule = load_coverage_rule() if rule is None else rule
    if not (np.isfinite(coverage) and np.isfinite(mcse)):
        return False
    if int(n_reps) < rule["min_reps"]:
        return False
    return bool(coverage + rule["mcse_z"] * mcse >= rule["min_coverage_plus_mcse"])


def _selector_key(family: Family, label: str) -> tuple:
    selector = family.selectors[label]
    return selector.source, selector.arm, selector.window, selector.normalisation, selector.seeds, selector.seed_invariant


def tier_counterpart(family: Family, contrast: Contrast) -> Contrast | None:
    """The contrast on the same selectors (source, arm, window, normalisation, seeds) at the other tier"""
    if contrast.a not in family.selectors or contrast.b not in family.selectors:
        return None
    own_tier = family.tier_of(contrast.a)
    found = []
    for other in family.contrasts:
        if other is contrast or other.a not in family.selectors or other.b not in family.selectors:
            continue
        tiers = {family.tier_of(other.a), family.tier_of(other.b)}
        if (len(tiers) == 1 and own_tier not in tiers and _selector_key(family, other.a) == _selector_key(
                family, contrast.a) and _selector_key(family, other.b) == _selector_key(family, contrast.b)):
            found.append(other)
    if len(found) > 1:
        raise ValueError(f"family {family.name}: contrast {contrast.name} has several counterparts at the other "
                         f"tier: {[other.name for other in found]}")
    return found[0] if found else None


def _reading_of(low: float, high: float) -> str:
    if not (np.isfinite(low) and np.isfinite(high)):
        return UNDEFINED_READING
    if high < 1.0:
        return "gain"
    if low > 1.0:
        return "loss"
    return "null"


def _estimate_row(estimates: pd.DataFrame, contrast: str, target: str, level: str, metric: str) -> pd.Series | None:
    match = estimates[(estimates.contrast == contrast) & (estimates.target == target)
                      & (estimates.lead_day == level) & (estimates.metric == metric)]
    if len(match) > 1:
        raise ValueError(f"contrast {contrast!r} has {len(match)} rows at target {target}, level {level}, "
                         f"metric {metric}")
    return match.iloc[0] if len(match) else None


def _band_eligible(estimate_log: float, draws_row: np.ndarray) -> bool:
    """A reading takes part in a band when its estimate is finite and its finite draws are at least two and spread"""
    finite = draws_row[np.isfinite(draws_row)]
    return bool(np.isfinite(estimate_log) and len(finite) >= 2 and np.ptp(finite) > 0)


def _exclusion_reason(band_name: str, estimate_log: float, draws_row: np.ndarray) -> str:
    """Why a reading is outside the band; a ratio of exactly 1 with all draws at 0 (the transfer selected
    the default, both sides are the same cell) is named as such, not as a generic lack of spread"""
    finite = draws_row[np.isfinite(draws_row)]
    if np.isfinite(estimate_log) and estimate_log == 0.0 and len(finite) >= 2 and not finite.any():
        return f"excluded from the {band_name} band: degenerate, ratio exactly 1 by construction (identical sides)"
    return (f"excluded from the {band_name} band: non-finite estimate, fewer than two finite "
            f"draws or no spread")


def evaluate_outcomes(estimates: pd.DataFrame, scores_by_target: dict[str, pd.DataFrame],
                      samples_by_target: dict[str, pd.DataFrame], family: Family, block_ids,
                      band_coverage: tuple[float, float, int] | None = None, community_set: str = "",
                      rule: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(outcomes, band): the primary readings of `family.outcomes` with one simultaneous band.

    All readings are resampled in one draw over the union of their weather blocks and ISO weeks
    (`intervals.joint_draw_counts`); the sup-t band is taken from those draws. With `band_coverage`
    = (simulated coverage, its MCSE, replications of that simulation) failing `band_coverage_rule_holds`
    (also when the replications are fewer than the rule's `min_reps`), the band is replaced by the
    percentile interval of each reading at alpha / (number of readings) from the same draws; without
    it the sup-t band stands and `coverage_rule` reads `not_supplied`. A reading that is not
    applicable, or that the band function excludes, stays in both tables with `used` False and the
    reason; the gain / loss / null reading is read off the band (`undefined` without one). A reading
    is `tier_dependent` when the same contrast at the other tier has a ratio on the other side of 1;
    `reported_reading` then replaces gain and loss by `tier_dependent`. Without that contrast
    (`counterpart_status` missing) `tier_dependent` is empty: the dependence was not assessed. The
    reading is `inferential` only when the coverage rule passed and the reading is in the band; the
    Bonferroni band after a failed rule has no simulated coverage of its own and stays a description,
    as does everything with `not_supplied`. Both bands are taken over the readings in use (the same
    eligibility in either branch, Bonferroni divides alpha by their number); `family_complete` is True
    when that is every declared reading. `rule` is the coverage rule (`load_coverage_rule`, default the
    constants); `community_set` is the setting the evaluation ran on (it keys the coverage with the family)
    and is written to both tables. Both tables are on the lead levels of the readings: the point estimate
    pools the hours of a level, the resampled draws average the per-day statistic, equal only for equal
    hours per lead day.
    """
    if family.outcomes is None or family.band is None:
        raise ValueError(f"family {family.name}: evaluate_outcomes needs `outcomes` and `band`")
    entries = family.outcomes
    n_readings = len(entries)
    kind, coverage_rule = BAND_KIND, "not_supplied"
    coverage, mcse, coverage_reps = (band_coverage if band_coverage is not None else (np.nan, np.nan, pd.NA))
    if band_coverage is not None:
        holds = band_coverage_rule_holds(coverage, mcse, coverage_reps, rule)
        coverage_rule = "passed" if holds else "failed"
        kind = BAND_KIND if holds else family.band["fallback"]
    rows = []
    for entry in entries:
        row = _estimate_row(estimates, entry["contrast"], entry["target"], entry["level"], entry["metric"])
        if row is None:
            raise ValueError(f"family {family.name}: no estimate row for outcome {entry}")
        rows.append(row)
    prepared, reasons = {}, {}
    week_sums = {}
    for position, (entry, row) in enumerate(zip(entries, rows)):
        if bool(row.not_applicable):
            reasons[position] = f"not applicable: {row.reason}"
            continue
        contrast = family.contrast(entry["contrast"])
        scores, sample = _contrast_inputs(entry["target"], scores_by_target, samples_by_target)
        d = _paired_d(scores, entry["target"], entry["level"], entry["metric"], contrast.a, contrast.b)
        if len(d) == 0:
            reasons[position] = "no community is scored on both sides"
            continue
        scope_key = entry["target"]
        if scope_key not in week_sums:
            week_sums[scope_key] = intervals.WeekSums(sample)
        prepared[position] = (contrast, d, inference._blocks_for(d, block_ids), week_sums[scope_key])
    positions = sorted(prepared)
    draws = np.empty((len(positions), 0))
    n_dropped_community_draws = {position: 0 for position in range(n_readings)}
    if positions:
        block_union = np.unique(np.concatenate([prepared[position][2] for position in positions]))
        week_union = np.unique(np.concatenate([prepared[position][3].weeks for position in positions]))
        block_counts, week_counts = intervals.joint_draw_counts(block_union, week_union, family.n_resamples,
                                                                family.seed)
        draws = np.empty((len(positions), family.n_resamples))
        for column, position in enumerate(positions):
            contrast, d, blocks, sums = prepared[position]
            entry = entries[position]
            days = intervals.level_days(entry["level"])
            draws[column], n_dropped_community_draws[position] = intervals.two_way_statistic(
                sums.side(d.index, (contrast.a, family.tier_of(contrast.a)), entry["metric"]),
                sums.side(d.index, (contrast.b, family.tier_of(contrast.b)), entry["metric"]),
                intervals.union_columns(block_union, blocks), days, days, block_counts,
                week_counts[:, intervals.union_columns(week_union, sums.weeks)], entry["metric"])
    estimates_log = np.array([float(rows[position].mean_log_ratio) for position in positions])
    low = np.full(n_readings, np.nan)
    high = np.full(n_readings, np.nan)
    used = np.zeros(n_readings, dtype=bool)
    critical, alpha_per_reading = np.nan, np.nan
    n_draws_used = {position: 0 for position in range(n_readings)}
    n_draws_dropped = {position: 0 for position in range(n_readings)}
    if positions and kind == BAND_KIND:
        band = intervals.sup_t_band_detailed(estimates_log, draws)
        critical = band.critical
        for column, position in enumerate(positions):
            low[position], high[position] = np.exp(band.lower[column]), np.exp(band.upper[column])
            used[position] = bool(band.used[column])
            n_draws_used[position], n_draws_dropped[position] = band.n_draws_used, band.n_draws_dropped
            if not used[position]:
                reasons[position] = _exclusion_reason("sup-t", estimates_log[column], draws[column])
        for position in set(range(n_readings)) - set(positions):
            n_draws_used[position], n_draws_dropped[position] = band.n_draws_used, band.n_draws_dropped
    elif positions:
        eligible = [_band_eligible(estimates_log[column], draws[column]) for column in range(len(positions))]
        n_eligible = int(sum(eligible))
        alpha_per_reading = (1.0 - inference.CONFIDENCE) / n_eligible if n_eligible else np.nan
        for column, position in enumerate(positions):
            finite = draws[column][np.isfinite(draws[column])]
            n_draws_used[position], n_draws_dropped[position] = int(len(finite)), int(len(draws[column]) - len(finite))
            if not eligible[column]:
                reasons[position] = _exclusion_reason("Bonferroni", estimates_log[column], draws[column])
                continue
            used[position] = True
            low[position] = np.exp(np.quantile(finite, alpha_per_reading / 2.0, method="lower"))
            high[position] = np.exp(np.quantile(finite, 1.0 - alpha_per_reading / 2.0, method="higher"))
    n_used = int(used.sum())
    family_complete = n_used == n_readings
    outcome_rows, band_rows = [], []
    for position, (entry, row) in enumerate(zip(entries, rows)):
        contrast = family.contrast(entry["contrast"])
        reading = _reading_of(low[position], high[position])
        inferential = coverage_rule == "passed" and bool(used[position])
        ratio = float(row.get("ratio", np.nan)) if not bool(row.not_applicable) else np.nan
        counterpart = tier_counterpart(family, contrast)
        counterpart_ratio, note, counterpart_status = np.nan, "", COUNTERPART_FOUND
        if counterpart is None:
            note = "no counterpart contrast (same selectors at the other tier) in the family"
            counterpart_status = COUNTERPART_MISSING
        else:
            other = _estimate_row(estimates, counterpart.name, entry["target"], entry["level"], entry["metric"])
            if other is None:
                note = f"counterpart {counterpart.name} has no row at this target, level and metric"
                counterpart_status = COUNTERPART_MISSING
            elif bool(other.not_applicable):
                note = f"counterpart {counterpart.name} not applicable: {other.reason}"
                counterpart_status = COUNTERPART_MISSING
            else:
                counterpart_ratio = float(other.ratio)
        tier_dependent = pd.NA if counterpart_status == COUNTERPART_MISSING else bool(
            np.isfinite(ratio) and np.isfinite(counterpart_ratio)
            and (ratio < 1.0 < counterpart_ratio or counterpart_ratio < 1.0 < ratio))
        reported = TIER_DEPENDENT_READING if tier_dependent is True and reading in ("gain", "loss") else reading
        key = dict(family=family.name, community_set=community_set, contrast=entry["contrast"], target=entry["target"], level=entry["level"],
                   metric=entry["metric"], tier=entry["tier"])
        outcome_rows.append(dict(
            key, role=row.get("role", ""), n_communities=row.n_communities,
            ratio=ratio,
            ci_low_two_way=row.get("ci_low_two_way", np.nan), ci_high_two_way=row.get("ci_high_two_way", np.nan),
            band_kind=kind, band_low=low[position], band_high=high[position], reading=reading,
            counterpart_contrast="" if counterpart is None else counterpart.name, counterpart_ratio=counterpart_ratio,
            counterpart_status=counterpart_status, counterpart_note=note, tier_dependent=tier_dependent,
            reported_reading=reported, reading_wording=reported if inferential else DESCRIPTIVE_WORDING,
            inferential=inferential, used_in_band=bool(used[position]),
            family_complete=family_complete))
        band_rows.append(dict(
            key, band_kind=kind, coverage_rule=coverage_rule, inferential=inferential, coverage=coverage, mcse=mcse,
            coverage_reps=coverage_reps,
            critical=critical, alpha_per_reading=alpha_per_reading, n_readings=n_readings, n_readings_used=n_used,
            family_complete=family_complete,
            n_draws_used=n_draws_used[position], n_draws_dropped=n_draws_dropped[position],
            n_dropped_community_draws=n_dropped_community_draws[position], used=bool(used[position]),
            mean_log_ratio=row.get("mean_log_ratio", np.nan), ratio=ratio, band_low=low[position],
            band_high=high[position], exclusion_reason=reasons.get(position, "")))
    outcome_table = pd.DataFrame(outcome_rows)
    outcome_table["tier_dependent"] = outcome_table.tier_dependent.astype("boolean")
    return outcome_table, pd.DataFrame(band_rows)


def by_quarter(samples_by_target: dict[str, pd.DataFrame], family: Family,
               denominators: pd.DataFrame) -> pd.DataFrame:
    """MAE ratio a/b over lead days 2-3 per community and local origin quarter, geomean over communities.
    No interval."""
    passing = denominators.loc[denominators.passes_floor, ["community_id", "target"]]
    rows = []
    for contrast in family.contrasts:
        if not contrast.by_quarter:
            continue
        for target in family.targets:
            sample = samples_by_target.get(target, pd.DataFrame())
            if sample.empty:
                continue
            sample = sample[sample.arm.isin([contrast.a, contrast.b]) & sample.lead_day.isin(QUARTER_LEAD_DAYS)]
            sample = sample.merge(passing, on=["community_id", "target"], how="inner")
            if sample.empty:
                continue
            local = pd.DatetimeIndex(sample.origin).tz_convert(scoring.LOCAL_TIMEZONE).tz_localize(None)
            sample = sample.assign(quarter=local.to_period("Q").astype(str))
            pooled = sample.groupby(["community_id", "quarter", "arm", "seed"], observed=True).agg(
                sum_abs_error=("sum_abs_error", "sum"), n_hours=("n_hours", "sum")).reset_index()
            pooled["mae"] = pooled.sum_abs_error / pooled.n_hours
            per_seed_mean = pooled.groupby(["community_id", "quarter", "arm"], observed=True).mae.mean().unstack("arm")
            if contrast.a not in per_seed_mean.columns or contrast.b not in per_seed_mean.columns:
                continue
            ratio = (per_seed_mean[contrast.a] / per_seed_mean[contrast.b]).dropna().rename("ratio").reset_index()
            origins = sample.groupby("quarter", observed=True).origin.nunique()
            for quarter, group in ratio.groupby("quarter"):
                value, count = scoring.geometric_mean_with_count(group.ratio)
                rows.append(dict(family=family.name, contrast=contrast.name, target=target, quarter=quarter,
                                 geomean_ratio=value, n_communities=count, n_origins=int(origins[quarter])))
    return pd.DataFrame(rows, columns=["family", "contrast", "target", "quarter", "geomean_ratio",
                                       "n_communities", "n_origins"])


def _selector_predictions(selector: Selector, sources: dict, target: str,
                          communities: list[int]) -> dict[int, pd.DataFrame]:
    grid_dir = pathlib.Path(sources[selector.source])
    rows = _selector_rows(_read_index(grid_dir), selector, target, communities, grid_dir)
    rows = rows[(rows.status == evaluation_io.RUN_STATUS) & (rows.tier == selector.tier)
                & (rows.arm == selector.arm)]
    if set(communities) - set(rows.community_id):
        raise evaluation_io.CommunityCoverageError(
            f"identity check: selector {selector.label} has aliased or missing {target} cells; only run cells "
            f"can be compared")
    frames: dict[int, list] = {community: [] for community in communities}
    for row in rows.itertuples():
        path = evaluation_io._resolve_table(grid_dir, row.path)
        frame = pd.read_parquet(path, columns=["seed", "origin", "lead_hour", "prediction"])
        if selector.seeds is not None:
            frame = frame[frame.seed.isin(selector.seeds)]
        frames[int(row.community_id)].append(frame)
    return {community: pd.concat(parts, ignore_index=True) for community, parts in frames.items()}


def identity_checks(family: Family, sources: dict, communities_by_target: dict[str, list[int]]) -> pd.DataFrame:
    """Compare the predictions of two selectors per community; raise when `expect_identical` is violated.

    Identical means the same rows (seed, origin, lead hour) and equal predictions, NaN equal to NaN.
    `expect_identical: true` is violated by any community that differs; `false` by all communities
    being identical (the two selectors then do not differ in what they are meant to differ in).
    The table is attached to the exception.
    """
    rows, violations = [], []
    for check in family.identity_checks:
        first, second = family.selectors[check.a], family.selectors[check.b]
        for target in check.targets:
            communities = list(communities_by_target[target])
            predictions_a = _selector_predictions(first, sources, target, communities)
            predictions_b = _selector_predictions(second, sources, target, communities)
            outcome = []
            for community in communities:
                merged = predictions_a[community].merge(predictions_b[community], on=["seed", "origin", "lead_hour"],
                                                  how="outer", suffixes=("_a", "_b"), indicator=True)
                both = merged[merged._merge == "both"]
                nan_mismatch = both.prediction_a.isna() ^ both.prediction_b.isna()
                difference = (both.prediction_a - both.prediction_b).abs().fillna(0.0)
                difference = difference.where(~nan_mismatch, np.inf)
                maximum = float(difference.max()) if len(difference) else np.nan
                identical = bool(len(both) and maximum == 0.0 and (merged._merge == "both").all())
                outcome.append(identical)
                rows.append(dict(a=check.a, b=check.b, target=target, community_id=community,
                                 expect_identical=check.expect_identical, max_abs_prediction_difference=maximum,
                                 n_rows=int(len(both)), n_rows_a=int(len(predictions_a[community])),
                                 n_rows_b=int(len(predictions_b[community])), identical=identical))
            violated = (not all(outcome)) if check.expect_identical else all(outcome)
            if violated:
                violations.append(f"{check.a} vs {check.b} on {target}: expected "
                                  f"{'identical' if check.expect_identical else 'different'} predictions, "
                                  f"{sum(outcome)} of {len(outcome)} communities identical")
    table = pd.DataFrame(rows)
    if violations:
        raise IdentityCheckError("identity check violated (pipeline defect): " + "; ".join(violations), table)
    return table


def crosscheck(estimates: pd.DataFrame, evaluation_dir) -> pd.DataFrame:
    """Rows of `weather_cost.csv` / `roster.csv` of an `evaluate_benchmark` output against the family's estimates.

    Joined on (kind, target, arm, lead_day) of the template-expanded contrasts. `diff_<column>` is the
    absolute difference (NaN equal to NaN counts as 0.0, one-sided NaN as inf); `max_abs_diff` the maximum
    over the compared columns of one row. Rows present in one side only carry `in_family` / `in_reference` False.
    """
    evaluation_dir = pathlib.Path(evaluation_dir)
    reference = []
    for kind, file_name in (("weather_cost", "weather_cost.csv"), ("roster", "roster.csv")):
        table = pd.read_csv(evaluation_dir / file_name, float_precision="round_trip")
        reference.append(table.assign(kind=kind))
    reference = pd.concat(reference, ignore_index=True)
    keys = ["kind", "target", "arm", "lead_day"]
    reference["lead_day"] = reference.lead_day.astype(str)
    own = estimates[estimates.kind.isin(["weather_cost", "roster"])]
    own = own[own.metric == "mase"]
    columns = [column for column in CROSSCHECK_COLUMNS if column in own.columns and column in reference.columns]
    joined = own[keys + columns].merge(reference[keys + columns], on=keys, how="outer", suffixes=("_family",
                                                                                                  "_reference"),
                                       indicator=True)
    out = joined[keys].copy()
    out["in_family"] = joined._merge.isin(["both", "left_only"]).to_numpy()
    out["in_reference"] = joined._merge.isin(["both", "right_only"]).to_numpy()
    for column in columns:
        left, right = joined[f"{column}_family"], joined[f"{column}_reference"]
        difference = (left - right).abs()
        difference = difference.where(~(left.isna() & right.isna()), 0.0)
        difference = difference.where(~(left.isna() ^ right.isna()), np.inf)
        out[f"diff_{column}"] = difference.to_numpy()
    both = out.in_family & out.in_reference
    diff_columns = [f"diff_{column}" for column in columns]
    out["max_abs_diff"] = np.where(both, out[diff_columns].max(axis=1), np.nan) if diff_columns else np.nan
    return out


def requested_communities(setting: str, targets, admitted: pd.DataFrame, community_sets: dict) -> dict:
    """The community set `--communities` asks for, per target, before any member is dropped for not being admitted"""
    if setting in community_sets:
        members = community_sets[setting]
        return {target: sorted(int(community)
                               for community in (members[target] if isinstance(members, dict) else members))
                for target in targets if not isinstance(members, dict) or target in members}
    return parse_communities_setting(setting, targets, admitted, community_sets)


def scored_communities(scores_by_target: dict[str, pd.DataFrame], labels_by_target: dict[str, list[str]]) -> dict:
    """Per target the communities with a score for every label of the family sample"""
    scored = {}
    for target, labels in labels_by_target.items():
        scores = scores_by_target.get(target, pd.DataFrame())
        found = [set(scores.loc[scores.arm == label, "community_id"].astype(int))
                 for label in labels] if len(scores) else []
        scored[target] = sorted(set.intersection(*found)) if found else []
    return scored


def community_count_table(requested: dict, scored: dict) -> pd.DataFrame:
    """Per target: requested and scored community counts and the ids missing or unexpected"""
    rows = [dict(target=target, expected_n=len(ids), scored_n=len(scored.get(target, [])),
                 missing=" ".join(map(str, sorted(set(ids) - set(scored.get(target, []))))),
                 unexpected=" ".join(map(str, sorted(set(scored.get(target, [])) - set(ids)))))
            for target, ids in requested.items()]
    return pd.DataFrame(rows, columns=["target", "expected_n", "scored_n", "missing", "unexpected"])


def check_community_counts(table: pd.DataFrame, family_name: str) -> None:
    """Refuse when the scored communities of a target are not the requested set"""
    wrong = table[(table.expected_n != table.scored_n) | (table.missing != "") | (table.unexpected != "")]
    if len(wrong):
        detail = "; ".join(f"{row.target}: expected {row.expected_n}, scored {row.scored_n}, missing "
                           f"[{row.missing}], unexpected [{row.unexpected}]" for row in wrong.itertuples())
        raise CommunityCountError(f"family {family_name}: scored communities differ from the requested set ({detail}); "
                                  f"a community was not admitted, has no common origin, failed the denominator "
                                  f"floor or was degenerate", table)


def cell_index_hashes(sources: dict) -> dict[str, str]:
    """sha256 of `cell_index.csv` per source directory that has one"""
    hashes = {}
    for name, path in sources.items():
        index_path = pathlib.Path(path) / CELL_INDEX_FILE
        if index_path.is_file():
            hashes[name] = hashlib.sha256(index_path.read_bytes()).hexdigest()
    return hashes


def provenance_fields(family: Family, sources: dict, families_path, argv: list[str], read_log: pd.DataFrame,
                      common_start, communities_by_target: dict) -> dict:
    """Provenance of one family evaluation: command line, families file and its sha256, the expanded family, the
    sources and their cell-index hashes, the cells read, the common start and the communities"""
    families_path = pathlib.Path(families_path)
    index_hashes = cell_index_hashes(sources)
    return dict(
        argv=argv, families_yaml=str(families_path),
        families_yaml_sha256=hashlib.sha256(families_path.read_bytes()).hexdigest(),
        family=json.loads(json.dumps(dataclasses.asdict(family), default=str)),
        sources={name: str(path) for name, path in sources.items()}, cell_index_sha256=index_hashes,
        n_cells_read={f"{row.selector}|{row.target}": int(row.n_index_rows) for row in read_log.itertuples()},
        common_start=None if common_start is None else pd.Timestamp(common_start).isoformat(),
        communities={target: list(map(int, ids)) for target, ids in communities_by_target.items()})


def parse_communities_setting(setting: str, targets, admitted: pd.DataFrame, community_sets: dict) -> dict:
    """`all` -> the admitted communities of each target, a set name -> its members that are admitted (a set
    given per target is read per target and must name every target of the family; a single-target family reads
    its own target's list and ignores the others), else explicit community ids"""
    admitted_by_target = {target: sorted(int(community)
                                         for community in admitted.loc[admitted[f"admitted_{target}"].astype(bool),
                                                                       "community_id"]) for target in targets}
    if setting == "all":
        return admitted_by_target
    if setting in community_sets:
        members = community_sets[setting]
        if isinstance(members, dict) and not set(targets) <= set(members):
            raise ValueError(f"community_sets.{setting} names the targets {sorted(members)}, the family has "
                             f"{sorted(targets)}")
        return {target: [community for community in (members[target] if isinstance(members, dict) else members)
                         if community in admitted_by_target[target]] for target in targets}
    if re.fullmatch(r"\d+(,\d+)*", setting):
        ids = evaluation_io.parse_communities(setting)
        return {target: list(ids) for target in targets}
    raise ValueError(f"--communities must be all, one of {sorted(community_sets)} or community ids, got {setting!r}")


SIZE_STRATUM_COLUMN = "size_stratum"
STRATUM_MIN_COMMUNITIES = 2
STRATUM_INTERVAL_FLAG_COLUMN = "interval_flag"
STRATUM_INTERVAL_FLAG = "descriptive_only"
STRATUM_KEY_COLUMNS = ("family", "contrast", "kind", "arm", "role", "target", "lead_day", "metric", "a", "b", "tier_a",
                       "tier_b", "devices_a", "devices_b", "device_mismatch")


def size_strata_definition(rule_path) -> dict:
    """`strata.size` of the rule file as {variable, cuts, labels}, the labels derived from `cuts`
    (`tuning_transfer.size_stratum_labels`); the family strata use `cuts`, not `loco_cuts`"""
    from rec_forecasting_benchmark.benchmark.tuning import tuning_transfer

    size = ((yaml.safe_load(pathlib.Path(rule_path).read_text()) or {}).get("strata") or {}).get("size")
    if not isinstance(size, dict) or "variable" not in size or "cuts" not in size:
        raise ValueError(f"{rule_path}: no `strata.size` mapping with `variable` and `cuts`")
    cuts = [float(cut) for cut in size["cuts"]]
    if not cuts or cuts != sorted(set(cuts)):
        raise ValueError(f"{rule_path}: strata.size.cuts must be strictly increasing, got {size['cuts']}")
    return dict(variable=str(size["variable"]), cuts=cuts, labels=tuning_transfer.size_stratum_labels(cuts))


def size_stratum_of(strata: pd.DataFrame, definition: dict, communities) -> dict[int, str]:
    """Size stratum per community from the strata table (`community_id` and the rule's variable): a value at a cut
    belongs to the lower stratum, as in the leave-one-out read-out of the tuning transfer
    (`loco_readout.csv`, `tuning_transfer.py`). A community without a finite value is refused."""
    variable = definition["variable"]
    missing_columns = [column for column in ("community_id", variable) if column not in strata.columns]
    if missing_columns:
        raise ValueError(f"the strata table lacks the columns {missing_columns}; the size strata need `community_id` "
                         f"and the rule's strata.size.variable `{variable}`")
    if strata.community_id.duplicated().any():
        raise ValueError(f"the strata table lists communities twice: {sorted(strata.community_id[strata.community_id.duplicated()])}")
    values = strata.set_index("community_id")[variable]
    communities = sorted(int(community) for community in communities)
    absent = [community for community in communities if community not in values.index
              or not np.isfinite(float(values[community]))]
    if absent:
        raise ValueError(f"no finite {variable} for communities {absent} in the strata table")
    positions = np.searchsorted(definition["cuts"], [float(values[community]) for community in communities],
                                side="left")
    return {community: definition["labels"][position] for community, position in zip(communities, positions)}


def estimates_by_size_stratum(scores_by_target: dict[str, pd.DataFrame], samples_by_target: dict[str, pd.DataFrame],
                              family: Family, block_ids, stratum_of: dict[int, str], definition: dict,
                              denominators: pd.DataFrame, admitted: pd.DataFrame,
                              excluded_by_target: dict[str, list[str]] | None = None,
                              devices: dict[str, frozenset] | None = None) -> pd.DataFrame:
    """`estimate_contrasts` on the family's sample restricted to the communities of each size stratum, descriptive.

    The family's common sample, its excluded labels and its devices stay as they are; only the communities change.
    A (stratum, target) with fewer than two scored communities gets no estimate: its rows keep the contrast keys,
    every value is NaN, `not_applicable` is True and `reason` says why; the same holds for any row the estimator
    returns with fewer than two communities. `n_communities_stratum` counts the target's scored communities in the
    stratum, `stratum_members` lists them. The rows are point estimates: the interval columns are kept but
    `interval_flag` reads `descriptive_only` (with few communities in few weather blocks, counted in `n_blocks`, no
    interval has been checked for coverage), and summaries print no strata intervals."""
    frames = []
    for label in definition["labels"]:
        members = {community for community, stratum in stratum_of.items() if stratum == label}
        scores, samples, counts, member_text = {}, {}, {}, {}
        for target in family.targets:
            target_scores = scores_by_target.get(target, pd.DataFrame())
            scored = sorted(int(community) for community in target_scores.community_id.unique()
                            if int(community) in members) \
                if len(target_scores) else []
            counts[target], member_text[target] = len(scored), " ".join(map(str, scored))
            keep = scored if len(scored) >= STRATUM_MIN_COMMUNITIES else []
            scores[target] = (target_scores[target_scores.community_id.isin(keep)] if len(target_scores)
                              else target_scores)
            target_sample = samples_by_target.get(target, pd.DataFrame())
            samples[target] = (target_sample[target_sample.community_id.isin(keep)] if len(target_sample)
                               else target_sample)
        table = estimate_contrasts(scores, samples, family, block_ids, excluded_by_target, devices)
        if table.empty:
            continue
        table = table.copy()
        table["n_communities_stratum"] = table.target.map(counts)
        table["stratum_members"] = table.target.map(member_text)
        small_stratum = table.n_communities_stratum < STRATUM_MIN_COMMUNITIES
        small_contrast = ~table.not_applicable.astype(bool) & (table.n_communities.fillna(0) < STRATUM_MIN_COMMUNITIES)
        too_small = small_stratum | small_contrast
        kept = set(STRATUM_KEY_COLUMNS) | {"n_communities_stratum", "stratum_members", "not_applicable", "reason",
                                           "n_communities"}
        for column in table.columns:
            if column not in kept:
                table.loc[too_small, column] = np.nan
        table.loc[small_stratum, "n_communities"] = table.loc[small_stratum, "n_communities_stratum"]
        table.loc[too_small, "not_applicable"] = True
        table.loc[too_small, "reason"] = [
            f"size stratum {label}: {int(count)} communities, fewer than {STRATUM_MIN_COMMUNITIES}; no estimate"
            for count in table.loc[too_small, "n_communities"]]
        table[STRATUM_INTERVAL_FLAG_COLUMN] = STRATUM_INTERVAL_FLAG
        table.insert(0, SIZE_STRATUM_COLUMN, label)
        table.insert(1, "stratum_variable", definition["variable"])
        frames.append(table)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
