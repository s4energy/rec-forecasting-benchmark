"""Error of an arm against a reference arm, split by local hour of day and by daily sky class.

Descriptive: where in the day and under which sky does one arm gain on another. Only lead hours 24-71 (lead
days 2 and 3) of the common sample enter. Per community, target, tier, arm and stratum the MAE is pooled over
every hour of the stratum; the contrast is the log MAE ratio arm/reference per community, so the community's
MASE denominator cancels, summarised with `inference.estimate` (geometric mean, weather-block bootstrap, count
of communities pointing the same way).

Sky class: the daily clear-sky index of a local day is the sum of INCA analysis `grad` over its hours
divided by the sum of the clear-sky GHI at the same hours. Its terciles per community over the days in
the sample give `overcast`, `mixed` and `clear`. The terciles are a convention of this analysis, not a
physical threshold: they balance the classes and take out each community's climate. A day missing any
irradiance hour gets no class and its hours leave the sky split only.
"""

import math

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import inference, scoring

LEAD_DAYS = ("2", "3")
SKY_CLASSES = ("overcast", "mixed", "clear")
HOUR_STRATUM = "local_hour"
SKY_STRATUM = "sky_class"
ALL_STRATUM = "all_hours"
ALL_HOURS_LABEL = "24-71"
ERROR_KEYS = ["community_id", "target", "arm", "tier"]


def lead_days_two_and_three(rows: pd.DataFrame) -> pd.DataFrame:
    """Prepared prediction rows (`scoring.prepare_predictions`) restricted to lead hours 24-71"""
    lead_day = rows["lead_day"].astype(int).astype(str)
    return rows.loc[lead_day.isin(LEAD_DAYS)]


def local_hour(time: pd.Series, timezone: str = scoring.LOCAL_TIMEZONE) -> pd.Series:
    """Hour of day in `timezone` of UTC timestamps"""
    return pd.to_datetime(time, utc=True).dt.tz_convert(timezone).dt.hour


def local_date(time: pd.Series, timezone: str = scoring.LOCAL_TIMEZONE) -> pd.Series:
    """Calendar date in `timezone` of UTC timestamps"""
    return pd.to_datetime(time, utc=True).dt.tz_convert(timezone).dt.date


def daily_clear_sky_index(irradiance: pd.Series, clear_sky: pd.Series,
                          timezone: str = scoring.LOCAL_TIMEZONE) -> pd.Series:
    """Sum of measured over sum of clear-sky irradiance per local day, both indexed by UTC time.

    A day with a missing irradiance hour or no clear-sky irradiance at all has no index.
    """
    frame = pd.DataFrame({"irradiance": irradiance, "clear_sky": clear_sky.reindex(irradiance.index)})
    frame["local_date"] = local_date(frame.index.to_series(), timezone).to_numpy()
    daily = frame.groupby("local_date").agg(irradiance=("irradiance", "sum"), clear_sky=("clear_sky", "sum"),
                                            missing=("irradiance", lambda values: values.isna().sum()))
    index = daily.irradiance / daily.clear_sky.where(daily.clear_sky > 0)
    return index.where(daily.missing == 0).dropna().rename("clear_sky_index")


def sky_classes(daily_index: pd.DataFrame) -> pd.DataFrame:
    """`daily_index` with columns community_id, local_date, clear_sky_index; adds the per-community tercile class"""
    codes = daily_index.groupby("community_id").clear_sky_index.transform(
        lambda values: pd.qcut(values, q=len(SKY_CLASSES), labels=False))
    return daily_index.assign(**{SKY_STRATUM: codes.map(dict(enumerate(SKY_CLASSES)))})


def stratum_errors(rows: pd.DataFrame, stratum_column: str) -> pd.DataFrame:
    """Pooled MAE per (community, target, arm, tier, stratum); rows without a stratum are left out"""
    rows = rows.loc[rows[stratum_column].notna()]
    absolute_error = (rows.prediction - rows.truth).abs()
    grouped = rows.assign(absolute_error=absolute_error).groupby(ERROR_KEYS + [stratum_column], observed=True)
    errors = grouped.agg(n_hours=("absolute_error", "size"), sum_abs_error=("absolute_error", "sum"),
                         mean_truth=("truth", "mean")).reset_index()
    errors["mae"] = errors.sum_abs_error / errors.n_hours
    totals = errors.groupby(ERROR_KEYS, observed=True).sum_abs_error.transform("sum")
    errors["error_share"] = errors.sum_abs_error / totals.where(totals > 0)
    return errors.rename(columns={stratum_column: "stratum"}).assign(stratum_kind=stratum_column)


def stratum_contrasts(errors: pd.DataFrame, block_ids, contrasts: list[tuple[str, str]]) -> pd.DataFrame:
    """One row per (stratum kind, target, tier, stratum, arm vs reference).

    A community enters a row only when both arms have a positive MAE in the stratum (night hours of
    generation are exactly zero for both when the truth is zero and the forecast clipped); the number of
    communities left out is reported in `n_without_positive_mae`. `reference_error_share` is the median over
    communities of the reference's share of its total 24-71 h absolute error falling into the stratum: where the
    error mass is.
    """
    rows = []
    for (kind, target, tier, stratum), cells in errors.groupby(["stratum_kind", "target", "tier", "stratum"],
                                                               observed=True, sort=True):
        by_community = cells.pivot(index="community_id", columns="arm", values="mae")
        share = cells.pivot(index="community_id", columns="arm", values="error_share")
        for arm, reference in contrasts:
            if arm not in by_community.columns or reference not in by_community.columns:
                continue
            paired = by_community[[arm, reference]].dropna()
            positive = paired[(paired[arm] > 0) & (paired[reference] > 0)]
            d = (np.log(positive[arm]) - np.log(positive[reference])).rename("d")
            row = dict(stratum_kind=kind, target=target, tier=tier, stratum=stratum, arm=arm, reference=reference,
                       **inference.estimate(d, block_ids))
            row.update(n_without_positive_mae=int(len(paired) - len(positive)),
                       reference_mae_median=float(paired[reference].median()) if len(paired) else math.nan,
                       arm_mae_median=float(paired[arm].median()) if len(paired) else math.nan,
                       reference_error_share=float(share[reference].median()) if reference in share else math.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def hourly_normalised_mae(errors: pd.DataFrame, tier: str, arms: list[str]) -> pd.DataFrame:
    """Error by local hour of day in percent of each community's mean truth over all evaluated hours.

    Reads `strata_errors.csv` rows: the `local_hour` rows give the MAE per hour, the `all_hours` row the
    community's mean level. Dividing every hour by the same all-hours level keeps communities of different size
    comparable without a per-hour ratio, which explodes at night for generation (both errors near zero).
    Returns one row per (target, arm, hour) with the median and quartiles over communities and their count.
    """
    selected = errors[(errors["tier"] == tier) & errors["arm"].isin(arms)]
    level = (selected[selected["stratum_kind"] == "all_hours"]
             .set_index(["community_id", "target", "arm"])["mean_truth"])
    if (level <= 0).any():
        raise ValueError("mean truth over all hours must be positive")
    hourly = selected[selected["stratum_kind"] == HOUR_STRATUM].copy()
    hourly["hour"] = hourly["stratum"].astype(int)
    keys = pd.MultiIndex.from_frame(hourly[["community_id", "target", "arm"]])
    hourly["normalised_mae_percent"] = 100.0 * hourly["mae"].to_numpy() / level.reindex(keys).to_numpy()
    if hourly["normalised_mae_percent"].isna().any():
        raise ValueError("an hourly row has no all-hours level for its community")
    summary = (hourly.groupby(["target", "arm", "hour"])["normalised_mae_percent"]
               .agg(median="median", q25=lambda values: values.quantile(0.25),
                    q75=lambda values: values.quantile(0.75), n_communities="size").reset_index())
    return summary
