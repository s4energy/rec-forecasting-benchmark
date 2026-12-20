"""Descriptive breakdowns of the benchmark estimates, written under `breakdown/`.

The basis is the per-target intersection sample, the one `roster_table` and `weather_cost_table`
stand on, never the control sample. Ratios are MAE ratios within a community (the MASE denominator cancels),
aggregated as the equal-weight geometric mean over communities. Descriptive only; the numbers carry no
interval.
"""

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import inference, scoring

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
FORECAST_DAYS = (2, 3)
STRATUM_COLUMN = "generation_stratum"
LEVEL_HEADLINE = inference.LEVEL_24_72H


def geomean_summary(frame: pd.DataFrame, keys: list[str], column: str = "ratio") -> pd.DataFrame:
    """Per `keys` group: geometric mean, median, min and max of `column` over communities, the community count and
    the count on the same side of 1 as the geometric mean"""
    columns = keys + ["geomean_ratio", "median_ratio", "min_ratio", "max_ratio", "n_communities", "n_same_sign"]
    if frame.empty:
        return pd.DataFrame(columns=columns)

    def summarise(group):
        values = group[column].to_numpy(dtype=float)
        mean_log = np.log(values).mean()
        same_sign = int((np.sign(np.log(values)) == np.sign(mean_log)).sum()) if mean_log != 0 else 0
        return pd.Series(dict(geomean_ratio=float(np.exp(mean_log)), median_ratio=float(np.median(values)),
                              min_ratio=float(values.min()), max_ratio=float(values.max()),
                              n_communities=int(len(values)), n_same_sign=same_sign))

    summary = frame.groupby(keys, observed=True).apply(summarise, include_groups=False).reset_index()[columns]
    return summary.astype({"n_communities": int, "n_same_sign": int})


def weather_cost_per_community(scores: pd.DataFrame) -> pd.DataFrame:
    """Per (community, target, arm, lead day): MAE in the forecast tier over MAE in the analysis tier; alias cells
    are left out"""
    trained = scores[~scores[scoring.ALIAS_COLUMN].fillna(False).astype(bool)] \
        if scoring.ALIAS_COLUMN in scores.columns else scores
    wide = trained.pivot_table(index=["community_id", "target", "arm", "lead_day"], columns="tier", values="mae",
                               observed=True).reset_index()
    wide = wide.dropna(subset=[inference.FORECAST_TIER, inference.ANALYSIS_TIER])
    wide = wide.rename(columns={inference.FORECAST_TIER: "mae_aifs", inference.ANALYSIS_TIER: "mae_analysis"})
    wide["ratio"] = wide["mae_aifs"] / wide["mae_analysis"]
    return wide[["community_id", "target", "arm", "lead_day", "mae_aifs", "mae_analysis", "ratio"]]


def roster_per_community(scores: pd.DataFrame, control_arm: str) -> pd.DataFrame:
    """Per (community, target, arm, tier, lead day): MAE of the arm over MAE of `control_arm`"""
    control = scores[scores.arm == control_arm][["community_id", "target", "tier", "lead_day", "mae"]].rename(
        columns={"mae": "control_mae"})
    merged = scores.merge(control, on=["community_id", "target", "tier", "lead_day"])
    merged = merged[merged.arm != control_arm].copy()
    merged["ratio"] = merged["mae"] / merged["control_mae"]
    return merged[["community_id", "target", "arm", "tier", "lead_day", "mae", "control_mae", "ratio"]]


def metric_agreement(scores: pd.DataFrame) -> pd.DataFrame:
    """Per target and tier at the `24-72h` level (lead hours 24..71): geometric-mean MASE and nRMSE and median
    absolute bias per arm, with the arm ranks under each"""
    headline = scores[scores.lead_day == LEVEL_HEADLINE]
    rows = []
    for (target, tier), group in headline.groupby(["target", "tier"], observed=True):
        per_arm = group.groupby("arm", observed=True).apply(lambda arm_rows: pd.Series(dict(
            mase_geomean=scoring.geometric_mean(arm_rows.mase),
            nrmse_geomean=scoring.geometric_mean(arm_rows.nrmse),
            abs_bias_median=float(arm_rows.bias.abs().median()))), include_groups=False)
        per_arm["rank_mase"] = per_arm.mase_geomean.rank()
        per_arm["rank_nrmse"] = per_arm.nrmse_geomean.rank()
        per_arm["rank_abs_bias"] = per_arm.abs_bias_median.rank()
        rows.append(per_arm.reset_index().assign(target=target, tier=tier))
    columns = ["target", "tier", "arm", "mase_geomean", "nrmse_geomean", "abs_bias_median",
               "rank_mase", "rank_nrmse", "rank_abs_bias"]
    return pd.concat(rows)[columns] if rows else pd.DataFrame(columns=columns)


def forecast_hour_statistics(origin_stats: pd.DataFrame, reportable: pd.DataFrame) -> pd.DataFrame:
    """Sufficient statistics of lead hours 24-71 (lead days 2 and 3) per cell, origin and lead day,
    failed origins removed, restricted to the (community, target) pairs the estimates stand on."""
    frame = origin_stats
    if scoring.FAILED_HOURS_COLUMN in frame.columns:
        frame = scoring.without_keys(frame, scoring.failed_sample_keys(
            frame, scoring.cell_keys(frame) + ["origin"]))
    frame = frame[frame.lead_day.astype(int).isin(FORECAST_DAYS)]
    pairs = reportable[["community_id", "target"]].drop_duplicates()
    frame = frame.merge(pairs, on=["community_id", "target"], how="inner")
    # origins are stored in UTC; month and season are those of the Europe/Vienna calendar
    local = pd.DatetimeIndex(frame.origin).tz_convert(scoring.LOCAL_TIMEZONE)
    return frame.assign(month_number=local.month.to_numpy(), season=pd.Series(local.month.to_numpy(), index=frame.index)
                        .map(SEASONS), month=local.strftime("%Y-%m"))


def cell_mae_by(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """MAE per (community, target, arm, tier, `column`), pooled over hours, then averaged over seeds"""
    keys = ["community_id", "target", "arm", "tier", "seed", column]
    pooled = frame.groupby(keys, observed=True).agg(
        sum_abs_error=("sum_abs_error", "sum"), n_hours=("n_hours", "sum")).reset_index()
    pooled["mae"] = pooled.sum_abs_error / pooled.n_hours
    return pooled.groupby(["community_id", "target", "arm", "tier", column], observed=True).agg(
        mae=("mae", "mean"), n_hours=("n_hours", "sum")).reset_index()


def seasonal_table(hours: pd.DataFrame, control_arm: str) -> pd.DataFrame:
    """Geometric-mean MAE ratios per meteorological season (DJF, MAM, JJA, SON of the local origin month).

    Two contrasts: the weather cost (forecast tier over analysis tier, alias cells left out) and every arm against
    `control_arm` in the forecast tier.

    Args:
        hours: output of `forecast_hour_statistics` (lead hours 24..71, with the `season` column).
        control_arm: the arm every roster ratio is taken against.

    Returns:
        One row per (contrast, target, arm, season) with the columns of `geomean_summary` and `n_hours`.
    """
    per_cell = cell_mae_by(hours, "season")
    aliased = (hours.groupby(["community_id", "target", "arm", "tier"], observed=True)[scoring.ALIAS_COLUMN].max()
               if scoring.ALIAS_COLUMN in hours.columns else None)
    if aliased is not None:
        per_cell = per_cell.merge(aliased.rename("aliased").reset_index(), on=["community_id", "target", "arm", "tier"])
        per_cell = per_cell.assign(aliased=per_cell.aliased.fillna(False).astype(bool))
    else:
        per_cell["aliased"] = False
    trained = per_cell[~per_cell.aliased]
    cost = trained.pivot_table(index=["community_id", "target", "arm", "season"], columns="tier", values="mae",
                               observed=True).reset_index()
    cost_hours = trained[trained.tier == inference.FORECAST_TIER][["community_id", "target", "arm", "season",
                                                                   "n_hours"]]
    cost = cost.dropna(subset=[inference.FORECAST_TIER, inference.ANALYSIS_TIER]).merge(
        cost_hours, on=["community_id", "target", "arm", "season"])
    cost["ratio"] = cost[inference.FORECAST_TIER] / cost[inference.ANALYSIS_TIER]
    cost_summary = geomean_summary(cost, ["target", "arm", "season"]).assign(contrast="weather_cost_aifs_vs_analysis")
    cost_summary = cost_summary.merge(cost.groupby(["target", "arm", "season"], observed=True).n_hours.sum()
                                      .rename("n_hours").reset_index(), on=["target", "arm", "season"])
    forecast = per_cell[per_cell.tier == inference.FORECAST_TIER]
    control = forecast[forecast.arm == control_arm][["community_id", "target", "season", "mae"]].rename(
        columns={"mae": "control_mae"})
    roster = forecast.merge(control, on=["community_id", "target", "season"])
    roster = roster[roster.arm != control_arm].assign(ratio=lambda frame: frame.mae / frame.control_mae)
    roster_summary = geomean_summary(roster, ["target", "arm", "season"]).assign(contrast="roster_vs_control_aifs")
    roster_summary = roster_summary.merge(roster.groupby(["target", "arm", "season"], observed=True).n_hours.sum()
                                          .rename("n_hours").reset_index(), on=["target", "arm", "season"])
    columns = ["contrast", "target", "arm", "season", "geomean_ratio", "median_ratio", "min_ratio", "max_ratio",
               "n_communities", "n_same_sign", "n_hours"]
    return pd.concat([cost_summary, roster_summary], ignore_index=True)[columns]


def bias_by_month_table(hours: pd.DataFrame) -> pd.DataFrame:
    """Per (target, arm, tier, local origin month): median over communities of bias / MAE and bias / mean truth"""
    keys = ["community_id", "target", "arm", "tier", "seed", "month"]
    pooled = hours.groupby(keys, observed=True).agg(
        sum_abs_error=("sum_abs_error", "sum"), sum_error=("sum_error", "sum"), sum_truth=("sum_truth", "sum"),
        n_hours=("n_hours", "sum")).reset_index()
    pooled["bias"] = pooled.sum_error / pooled.n_hours
    pooled["mae"] = pooled.sum_abs_error / pooled.n_hours
    pooled["mean_truth"] = pooled.sum_truth / pooled.n_hours
    per_cell = pooled.groupby(["community_id", "target", "arm", "tier", "month"], observed=True)[
        ["bias", "mae", "mean_truth"]].mean().reset_index()
    with np.errstate(divide="ignore", invalid="ignore"):
        per_cell["bias_over_mae"] = per_cell.bias / per_cell.mae
        per_cell["bias_over_mean_truth"] = per_cell.bias / per_cell.mean_truth
    per_cell = per_cell.replace([np.inf, -np.inf], np.nan)
    summary = per_cell.groupby(["target", "arm", "tier", "month"], observed=True).agg(
        median_bias_over_mae=("bias_over_mae", "median"),
        median_bias_over_mean_truth=("bias_over_mean_truth", "median"),
        n_communities=("community_id", "nunique")).reset_index()
    return summary


def build_breakdowns(family: pd.DataFrame, intersection_stats: pd.DataFrame, strata: pd.DataFrame,
                     control_arm: str) -> dict[str, pd.DataFrame]:
    """The eight tables of `breakdown/`, keyed by file name.

    `family`: seed-mean scores of the per-target intersection samples (the estimates' basis).
    `intersection_stats`: the origin statistics of the same samples, for the splits that need hours.
    `strata`: community_id -> generation_stratum.
    """
    scores = family
    weather_cost = weather_cost_per_community(scores)
    roster = roster_per_community(scores, control_arm)
    tables = {
        "per_community_weather_cost.csv": weather_cost,
        "per_community_roster.csv": roster,
        "roster_by_tier_and_lead.csv": geomean_summary(roster, ["target", "arm", "tier", "lead_day"]),
    }
    stratum_lookup = strata[["community_id", STRATUM_COLUMN]].drop_duplicates("community_id")
    generation_cost = weather_cost[weather_cost.target == scoring.GENERATION_TARGET].merge(stratum_lookup,
                                                                                           on="community_id")
    tables["weather_cost_by_stratum.csv"] = geomean_summary(generation_cost, ["arm", "lead_day", STRATUM_COLUMN])
    generation_roster = roster[(roster.target == scoring.GENERATION_TARGET)
                               & (roster.tier == inference.FORECAST_TIER)
                               & (roster.lead_day == LEVEL_HEADLINE)].merge(stratum_lookup, on="community_id")
    tables["roster_by_stratum.csv"] = geomean_summary(generation_roster, ["arm", STRATUM_COLUMN])
    hours = forecast_hour_statistics(intersection_stats, scores)
    tables["seasonal.csv"] = seasonal_table(hours, control_arm)
    tables["metric_agreement.csv"] = metric_agreement(scores)
    tables["bias_by_month.csv"] = bias_by_month_table(hours)
    return tables
