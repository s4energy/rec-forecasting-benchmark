"""Secondary metrics of the roster from stored per-community scores.

Relative metrics follow the mould of AvgRelMAE: per community the metric of a model over the metric of the reference
(seasonal naive) on the same target, tier, window, normalisation and lead day, then the geometric mean over communities.
R2 is the per-community pooled R2 of the score files, summarised by its median over communities. The normalised MAE
(nMAE, MAE in percent of the community's mean level, `tabulate_absolute_errors.py`) is summarised by its median too.
"""

import numpy as np
import pandas as pd

REFERENCE_ARM = "seasonal_naive_168"
MATCH_KEYS = ["community_id", "target", "tier", "window", "normalisation", "lead_day"]
GROUP_KEYS = ["target", "arm", "tier", "window", "normalisation", "lead_day"]


def relative_to_reference(scores: pd.DataFrame, metric: str, reference_arm: str = REFERENCE_ARM,
                          extra_keys: tuple = ()) -> pd.DataFrame:
    """One row per (community, model, extra keys): metric over the reference's metric of the same community and cell"""
    reference = scores[scores.arm == reference_arm][MATCH_KEYS + [metric]]
    if reference.duplicated(MATCH_KEYS).any():
        reference = reference.groupby(MATCH_KEYS, as_index=False)[metric].mean()
    merged = scores.merge(reference.rename(columns={metric: "reference_value"}), on=MATCH_KEYS, how="inner")
    usable = (merged[metric] > 0) & (merged.reference_value > 0)
    merged = merged[usable].copy()
    merged["relative"] = merged[metric] / merged.reference_value
    return merged[MATCH_KEYS + ["arm", *extra_keys, "relative"]]


def geometric_mean_relative(scores: pd.DataFrame, metric: str, reference_arm: str = REFERENCE_ARM,
                            extra_keys: tuple = ()) -> pd.DataFrame:
    """Geometric mean over communities of `relative_to_reference`, with the number of communities used"""
    relative = relative_to_reference(scores, metric, reference_arm, extra_keys)
    keys = GROUP_KEYS + list(extra_keys)
    grouped = relative.groupby(keys, as_index=False).agg(
        log_mean=("relative", lambda values: float(np.log(values).mean())),
        n_communities=("relative", "size"))
    grouped[f"avg_rel_{metric}"] = np.exp(grouped.pop("log_mean"))
    return grouped


def median_over_communities(scores: pd.DataFrame, column: str) -> pd.DataFrame:
    """Median of a per-community column over communities, per model cell"""
    return (scores.dropna(subset=[column]).groupby(GROUP_KEYS, as_index=False)
            .agg(**{f"{column}_median": (column, "median"), f"n_communities_{column}": (column, "size")}))


def seed_spread(scores_per_seed: pd.DataFrame, metric: str = "mae",
                reference_arm: str = REFERENCE_ARM) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per model with more than one seed: the relative metric per seed, and its range over seeds"""
    seeds_per_arm = scores_per_seed.groupby("arm").seed.nunique()
    multi_seed_arms = seeds_per_arm[seeds_per_arm > 1].index
    candidates = scores_per_seed[scores_per_seed.arm.isin(multi_seed_arms) | (scores_per_seed.arm == reference_arm)]
    per_seed = geometric_mean_relative(candidates, metric, reference_arm, extra_keys=("seed",))
    per_seed = per_seed[per_seed.arm != reference_arm]
    column = f"avg_rel_{metric}"
    spread = per_seed.groupby(GROUP_KEYS, as_index=False).agg(
        n_seeds=("seed", "nunique"), minimum=(column, "min"), maximum=(column, "max"))
    spread["range"] = spread.maximum - spread.minimum
    return per_seed, spread


NORMALISED_NON_ARM_COLUMNS = ("community_code", "mean_truth")


def median_normalised_mae(normalised: pd.DataFrame, target: str, tier: str, lead_day: str) -> pd.DataFrame:
    """Median over communities of the nMAE per arm, from one `normalised_mae_<target>_<tier>.csv` (one row per
    community, one column per arm, plus `mean_truth`); also the range of the communities' mean level"""
    arms = [column for column in normalised.columns if column not in NORMALISED_NON_ARM_COLUMNS]
    return pd.DataFrame([dict(target=target, tier=tier, lead_day=lead_day, arm=arm,
                              nmae_percent_median=float(normalised[arm].median()),
                              n_communities=int(normalised[arm].notna().sum()),
                              mean_truth_min=float(normalised.mean_truth.min()),
                              mean_truth_max=float(normalised.mean_truth.max())) for arm in arms])
