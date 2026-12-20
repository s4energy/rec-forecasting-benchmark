"""Absolute MAE in kWh per community and model, on the scorer's family sample.

The headline ratios hide the size of the errors. This table gives the pooled MAE of the
lead-hour window (default `24-72h`, lead hours 24-71) per community and arm, in the target's unit
(kWh per hour), on the same common sample the scorer used for the ratios.
"""

import pandas as pd

LEAD_WINDOW_DEFAULT = "24-72h"


def family_scores(per_community_roster: pd.DataFrame, control_arm: str) -> pd.DataFrame:
    """Seed-mean MAE per (community_id, arm, tier, lead_day) on the FAMILY sample, from evaluate_benchmark's
    `breakdown/per_community_roster.csv` (columns community_id, arm, tier, lead_day, mae, control_mae).

    `scores_seed_mean.parquet` is pooled on the control-level sample (every origin of the control arm); the roster and
    the ratios use the family intersection. The two differ as soon as an arm of the family lacks an origin, so the
    absolute table reads the family rows. The control arm has no rows of its own there; its MAE is the
    `control_mae` column, which must be the same for every arm of a (community_id, tier, lead_day).
    """
    keys = ["community_id", "tier", "lead_day"]
    spread = per_community_roster.groupby(keys)["control_mae"].agg(lambda values: values.max() - values.min())
    if (spread > 1e-9 * per_community_roster.groupby(keys)["control_mae"].max()).any():
        raise ValueError("control_mae differs between arms of one community, tier and lead window")
    control = per_community_roster.groupby(keys, as_index=False)["control_mae"].first().rename(
        columns={"control_mae": "mae"})
    control["arm"] = control_arm
    arms = per_community_roster[keys + ["arm", "mae"]]
    frame = pd.concat([arms, control[keys + ["arm", "mae"]]], ignore_index=True)
    frame["lead_day"] = frame["lead_day"].astype(str)
    return frame


def absolute_mae_by_community(seed_mean_scores: pd.DataFrame, arms: list[str], tier: str,
                              lead_window: str = LEAD_WINDOW_DEFAULT) -> pd.DataFrame:
    """Wide table: one row per community_id, one column per arm in the given order, values = MAE.

    Raises when an arm is missing for a community, so a gap never reads as a smaller table.
    """
    selected = seed_mean_scores[(seed_mean_scores["tier"] == tier)
                                & (seed_mean_scores["lead_day"].astype(str) == lead_window)
                                & (seed_mean_scores["arm"].isin(arms))]
    if selected.duplicated(subset=["community_id", "arm"]).any():
        raise ValueError("more than one row per (community_id, arm); filter window/normalisation first")
    wide = selected.pivot(index="community_id", columns="arm", values="mae")
    missing_arms = [arm for arm in arms if arm not in wide.columns]
    if missing_arms:
        raise ValueError(f"arms not in the scores: {missing_arms}")
    wide = wide[arms]
    if wide.isna().any().any():
        incomplete = wide[wide.isna().any(axis=1)].index.tolist()
        raise ValueError(f"communities without a value for every arm: {incomplete}")
    return wide.sort_index()


def with_community_codes(wide: pd.DataFrame, community_code_map: pd.DataFrame) -> pd.DataFrame:
    """`wide` re-indexed from community_id to `community_code` (map columns `community_id`, `community_code`),
    sorted; raises for an id without a code"""
    codes = community_code_map.set_index("community_id")["community_code"]
    unmapped = sorted(set(wide.index) - set(codes.index))
    if unmapped:
        raise ValueError(f"community_id without community code: {unmapped}")
    coded = wide.copy()
    coded.index = codes.loc[wide.index].values
    coded.index.name = "community_code"
    return coded.sort_index()


def evaluation_mean_truth(strata_errors: pd.DataFrame, seed_mean_wide: pd.DataFrame, tier: str,
                          tolerance: float = 1e-6) -> pd.Series:
    """Mean truth (kWh per hour) per community_id over the evaluated hours, from the `all_hours` rows of
    `stratify_errors.py`'s `strata_errors.csv`.

    The truth does not depend on the arm, so every arm must report the same mean; and the strata sample must be the
    scorer's sample, checked by requiring each arm's strata MAE to equal its seed-mean MAE in `seed_mean_wide`
    (output of `absolute_mae_by_community`, same tier). Raises on any mismatch instead of normalising by another sample.
    """
    rows = strata_errors[(strata_errors["stratum_kind"] == "all_hours") & (strata_errors["tier"] == tier)]
    spread = rows.groupby("community_id")["mean_truth"].agg(lambda values: values.max() - values.min())
    if (spread > tolerance * rows.groupby("community_id")["mean_truth"].max()).any():
        raise ValueError(f"mean truth differs between arms for community_id {spread[spread > 0].index.tolist()}")
    missing = sorted(set(seed_mean_wide.index) - set(rows["community_id"]))
    if missing:
        raise ValueError(f"no strata rows for community_id {missing}")
    for arm in seed_mean_wide.columns:
        strata_mae = rows[rows["arm"] == arm].groupby("community_id")["mae"].mean()
        if strata_mae.empty:
            raise ValueError(f"arm {arm} has no strata rows")
        relative = (strata_mae.reindex(seed_mean_wide.index) / seed_mean_wide[arm] - 1).abs()
        if relative.isna().any() or (relative > tolerance).any():
            raise ValueError(f"strata MAE of {arm} differs from the scorer's seed-mean MAE (max rel. "
                             f"{relative.max():.2e}); the strata sample is not the scored sample")
    return rows.groupby("community_id")["mean_truth"].first().reindex(seed_mean_wide.index)


def normalised_mae_percent(seed_mean_wide: pd.DataFrame, mean_truth: pd.Series) -> pd.DataFrame:
    """MAE as percent of the community's mean truth over the evaluated hours (nMAE)."""
    if (mean_truth <= 0).any() or mean_truth.isna().any():
        raise ValueError("mean truth must be positive for every community")
    return seed_mean_wide.div(mean_truth, axis=0) * 100.0
