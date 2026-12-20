"""Descriptive statistics of the admitted communities and the first origin at which a community can be trained.

Describes, it does not judge: every function returns numbers, none decides whether the communities
with a long history are representative of the others. All statistics run on one common calendar
(`describe_start` to the end of the last origin day) so that every community is seen over the same
months; calendar quantities are taken in the local time zone, the series themselves are UTC hours as
`rec_forecasting_benchmark.benchmark.run.data_loading.load_community_hourly` returns them.
"""

import numpy as np
import pandas as pd

TIMEZONE = "Europe/Vienna"
NIGHT_LOCAL_HOURS = (23, 0, 1, 2)
BOUNDARY_WEEKS = 4
MIN_VALID_DAYS_PER_MONTH = 15
HORIZON_HOURS = 72
PROFILE_METADATA_COLUMNS = ["community_id", "history_group", "data_start", "months_before_window",
                            "weather_block", "generation_stratum"]


def describe_period(describe_start: str, window_end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC bounds [start, end) from local midnight of `describe_start` to the end of the local day `window_end`"""
    start = pd.Timestamp(describe_start).tz_localize(TIMEZONE).tz_convert("UTC")
    end = (pd.Timestamp(window_end) + pd.Timedelta(days=1)).tz_localize(TIMEZONE).tz_convert("UTC")
    return start, end


def share_explained_by_groups(values: pd.Series, groups: pd.Series) -> float:
    """R squared of the group means: between group sum of squares over the total sum of squares"""
    valid = values.notna()
    values, groups = values[valid], groups[valid]
    total = ((values - values.mean()) ** 2).sum()
    if len(values) < 2 or total == 0:
        return float("nan")
    group_means = values.groupby(groups).transform("mean")
    return float(1.0 - ((values - group_means) ** 2).sum() / total)


def autocorrelation(series: pd.Series, lag_hours: int) -> float:
    """Pearson correlation of the hourly series with itself `lag_hours` earlier, missing hours dropped pairwise"""
    pair = pd.concat([series, series.shift(lag_hours)], axis=1).dropna()
    if len(pair) < 3 or pair.iloc[:, 0].std() == 0 or pair.iloc[:, 1].std() == 0:
        return float("nan")
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))


def mean_meters_of_boundary(meters: pd.Series, at_start: bool) -> float:
    """Mean meter count over the first (`at_start`) or last `BOUNDARY_WEEKS` weeks of the series"""
    boundary = pd.Timedelta(weeks=BOUNDARY_WEEKS)
    if at_start:
        return float(meters[meters.index < meters.index[0] + boundary].mean())
    return float(meters[meters.index > meters.index[-1] - boundary].mean())


def monthly_level_trend(consumption: pd.Series, meters: pd.Series) -> float:
    """Slope over the months of the monthly mean consumption per meter, as a share of its mean per month"""
    local_month = consumption.index.tz_convert(TIMEZONE).tz_localize(None).to_period("M")
    per_month = []
    for month, month_consumption in consumption.groupby(local_month):
        if month_consumption.notna().sum() < MIN_VALID_DAYS_PER_MONTH * 24:
            continue
        month_meters = meters[month_consumption.index].mean()
        if month_meters > 0:
            per_month.append(month_consumption.mean() / month_meters)
    if len(per_month) < 3 or np.mean(per_month) == 0:
        return float("nan")
    slope = np.polyfit(np.arange(len(per_month)), per_month, 1)[0]
    return float(slope / np.mean(per_month))


def describe_community(hourly: pd.DataFrame, describe_start: str, window_end: str) -> dict:
    """The profile statistics of one community from its hourly frame (time, consumption, generation, reporting_count)"""
    start, end = describe_period(describe_start, window_end)
    frame = hourly.set_index("time").sort_index()
    frame = frame[(frame.index >= start) & (frame.index < end)]
    if frame.empty:
        raise ValueError(f"no hourly data between {start} and {end}")
    frame = frame.reindex(pd.date_range(start, end - pd.Timedelta(hours=1), freq="h"))
    consumption, generation, meters = frame["consumption"], frame["generation"], frame["reporting_count"]
    local = frame.index.tz_convert(TIMEZONE)

    meters_start = mean_meters_of_boundary(meters, at_start=True)
    meters_end = mean_meters_of_boundary(meters, at_start=False)
    both = consumption.notna() & generation.notna()
    night = pd.Series(local.hour, index=frame.index).isin(NIGHT_LOCAL_HOURS)
    local_hour = pd.Series(local.hour, index=frame.index)
    weekday_hour = pd.Series(local.dayofweek * 24 + local.hour, index=frame.index)
    consumption_mean = float(consumption.mean())
    return {
        "meters_start": meters_start,
        "meters_end": meters_end,
        "meter_growth": meters_end / meters_start - 1.0,
        "consumption_mean_kwh": consumption_mean,
        "consumption_per_meter_kwh": consumption_mean / float(meters.mean()),
        "generation_mean_kwh": float(generation.mean()),
        "generation_to_consumption": float(generation[both].sum() / consumption[both].sum()),
        "consumption_cv": float(consumption.std() / consumption_mean),
        "daily_profile_share": share_explained_by_groups(consumption, local_hour),
        "weekly_profile_share": share_explained_by_groups(consumption, weekday_hour),
        "acf_consumption_1h": autocorrelation(consumption, 1),
        "acf_consumption_24h": autocorrelation(consumption, 24),
        "acf_consumption_168h": autocorrelation(consumption, 168),
        "acf_generation_24h": autocorrelation(generation, 24),
        "night_generation_share": float(generation[night].sum() / generation.sum()),
        "consumption_level_trend_per_month": monthly_level_trend(consumption, meters),
    }


def history_group(months_before_window: float, long_history_min_months: float) -> str:
    """`long` when the community has at least `long_history_min_months` of data before the window, else `short`"""
    return "long" if months_before_window >= long_history_min_months else "short"


def first_trainable_origin(first_data_hour: pd.Timestamp, training_weeks: int, feature_lookback_hours: int) -> pd.Timestamp:
    """First local midnight with `training_weeks` * 168 + `feature_lookback_hours` hours of data before it"""
    needed_until = first_data_hour + pd.Timedelta(hours=training_weeks * 168 + feature_lookback_hours)
    local_needed = needed_until.tz_convert(TIMEZONE)
    midnight = local_needed.normalize()
    return midnight if midnight == local_needed else midnight + pd.Timedelta(days=1)


def markdown_table(frame: pd.DataFrame) -> str:
    """`frame` as a Markdown table, floats with four significant digits"""
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    cells = ["| " + " | ".join(f"{value:.4g}" if isinstance(value, float) else str(value) for value in row) + " |"
             for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *cells])
