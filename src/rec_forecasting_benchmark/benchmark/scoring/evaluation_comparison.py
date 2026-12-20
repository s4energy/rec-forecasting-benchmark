"""Window sensitivity: the estimates of one evaluation against those of a reference evaluation that
differs only in its common start.

Both directories are outputs of `evaluate_benchmark.py`. Every estimate row of either run appears in
the comparison; a row present in only one run, or a ratio that is not applicable in one of them,
carries a NaN change instead of disappearing. Ranks are taken within one roster column, so a rank
change means two arms swapped places against the control under the other window.
"""

import json
import pathlib

import numpy as np
import pandas as pd

ESTIMATE_KEYS = {
    "weather_cost": ["target", "arm", "lead_day"],
    "roster": ["target", "arm", "tier", "lead_day"],
    "lead_day_profile": ["target", "arm", "tier", "contrast"],
}
CARRIED_COLUMNS = ["ratio", "ci_low", "ci_high", "n_communities", "n_same_sign"]
RANK_GROUP = ["target", "tier", "lead_day"]
MUST_AGREE = ["communities", "arms", "tiers", "control_arm", "roster_window", "control_window", "arm_windows",
              "daylight_zenith_limit", "targets", "normalisation",
              "predictions_dir", "n_resamples", "seed", "interval_methods",
              "roster_tiers", "lead_day_profile_arms"]
DEFAULT_SETTINGS = dict(targets=["consumption", "generation"], roster_tiers=["aifs"], arm_windows={},
                        daylight_zenith_limit=None)
PROVENANCE_FILE = "evaluation_provenance.json"
SAMPLE_LOG_FILE = "common_sample_log.csv"


class IncomparableRunsError(ValueError):
    """The two evaluations differ in more than their common start"""


def read_provenance(run_dir: pathlib.Path) -> dict:
    """The provenance sidecar of an `evaluate_benchmark.py` output directory; FileNotFoundError when absent"""
    path = pathlib.Path(run_dir) / PROVENANCE_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; not an output directory of evaluate_benchmark.py")
    return json.loads(path.read_text())


def check_comparable(reference: dict, variant: dict) -> None:
    """Refuse runs that differ in a `MUST_AGREE` setting; a sidecar without `targets` read both targets, without
    `roster_tiers` the forecast tier only, without `lead_day_profile_arms` the control only, without
    `control_window` the roster window, without `arm_windows` none, without `daylight_zenith_limit` all hours"""
    def setting(provenance: dict, key: str):
        if key == "lead_day_profile_arms" and key not in provenance:
            return [provenance.get("control_arm")]
        if key == "control_window" and key not in provenance:
            return provenance.get("roster_window")
        return provenance.get(key, DEFAULT_SETTINGS.get(key))

    differing = [key for key in MUST_AGREE if setting(reference, key) != setting(variant, key)]
    if differing:
        raise IncomparableRunsError(
            "the runs differ in " + ", ".join(f"{key} ({setting(reference, key)!r} vs {setting(variant, key)!r})"
                                              for key in differing))


def compare_estimates(reference: pd.DataFrame, variant: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per estimate key of either run: both ratios, intervals and counts, and the relative change"""
    columns = keys + [column for column in CARRIED_COLUMNS if column in reference.columns]
    merged = reference[columns].merge(variant[columns], on=keys, how="outer",
                                      suffixes=("_reference", "_variant"), indicator=True)
    merged["present_in"] = merged.pop("_merge").map(
        {"both": "both", "left_only": "reference", "right_only": "variant"}).astype(str)
    with np.errstate(divide="ignore", invalid="ignore"):
        merged["relative_change"] = merged.ratio_variant / merged.ratio_reference - 1.0
    merged["relative_change"] = merged.relative_change.replace([np.inf, -np.inf], np.nan)
    return merged.sort_values(keys).reset_index(drop=True)


def add_roster_ranks(roster: pd.DataFrame) -> pd.DataFrame:
    """Rank of each arm's ratio within (target, tier, lead_day), per run; 1 = lowest ratio"""
    roster = roster.copy()
    for side in ("reference", "variant"):
        roster[f"rank_{side}"] = roster.groupby(RANK_GROUP)[f"ratio_{side}"].rank(method="min")
    roster["rank_changed"] = (roster.rank_reference != roster.rank_variant) & roster.present_in.eq("both")
    return roster


def sample_sizes(reference_dir: pathlib.Path, variant_dir: pathlib.Path) -> pd.DataFrame:
    """Kept sample keys per (level, target) of both runs and the number the variant's common start removed"""
    keys = ["level", "target"]
    reference = pd.read_csv(pathlib.Path(reference_dir) / SAMPLE_LOG_FILE)[keys + ["kept_keys"]]
    variant = pd.read_csv(pathlib.Path(variant_dir) / SAMPLE_LOG_FILE)[keys + ["kept_keys"]]
    merged = reference.merge(variant, on=keys, how="outer", suffixes=("_reference", "_variant"))
    merged["removed_by_window"] = merged.kept_keys_reference - merged.kept_keys_variant
    return merged


def summarise(comparisons: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per table: rows compared, the largest absolute relative change and where, rank changes"""
    rows = []
    for name, table in comparisons.items():
        keys = ESTIMATE_KEYS[name]
        changes = table.relative_change.abs()
        row: dict[str, object] = dict(table=name, n_rows=len(table), n_compared=int(changes.notna().sum()),
                   n_only_one_run=int(table.present_in.ne("both").sum()))
        if changes.notna().any():
            largest = table.loc[changes.idxmax()]
            row.update(max_abs_relative_change=float(changes.max()),
                       largest_at=" / ".join(str(largest[key]) for key in keys))
        else:
            row.update(max_abs_relative_change=np.nan, largest_at="")
        row["n_rank_changes"] = int(table.rank_changed.sum()) if "rank_changed" in table.columns else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def compare_runs(reference_dir: pathlib.Path, variant_dir: pathlib.Path) -> dict[str, pd.DataFrame]:
    """Tables `window_sensitivity_<name>`, `window_sensitivity_samples` and `window_sensitivity_summary`"""
    reference_dir, variant_dir = pathlib.Path(reference_dir), pathlib.Path(variant_dir)
    reference_provenance, variant_provenance = read_provenance(reference_dir), read_provenance(variant_dir)
    check_comparable(reference_provenance, variant_provenance)
    comparisons = {}
    for name, keys in ESTIMATE_KEYS.items():
        reference = pd.read_csv(reference_dir / f"{name}.csv")
        variant = pd.read_csv(variant_dir / f"{name}.csv")
        comparisons[name] = compare_estimates(reference, variant, keys)
    comparisons["roster"] = add_roster_ranks(comparisons["roster"])
    tables = {f"window_sensitivity_{name}": table for name, table in comparisons.items()}
    tables["window_sensitivity_samples"] = sample_sizes(reference_dir, variant_dir)
    summary = summarise(comparisons)
    summary.insert(0, "variant_common_start", str(variant_provenance.get("common_start")))
    summary.insert(0, "reference_common_start", str(reference_provenance.get("common_start")))
    summary.insert(0, "reference_dir", str(reference_dir))
    tables["window_sensitivity_summary"] = summary
    return tables
