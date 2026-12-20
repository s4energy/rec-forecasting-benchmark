"""Outage mask, null weather days and forecast gap days, applied identically in every arm and tier"""

import numpy as np
import pandas as pd

OUTAGE_MEDIAN_WINDOW_HOURS = 168
OUTAGE_MEDIAN_MIN_PERIODS = 24
OUTAGE_REPORTING_SHARE = 0.5


class ForecastTierLacksColumns(ValueError):
    """A grid asks the forecast tier for weather columns its files do not carry. A configuration error of
    the whole grid, not of one cell: it stops the run instead of failing every cell with a bare KeyError."""


def require_forecast_columns(forecast_frames: dict | None, columns: list[str], purpose: str) -> None:
    """Checks that the forecast frames carry `columns` (no check without frames).

    Raises:
        ForecastTierLacksColumns: a requested column is missing; `purpose` names the caller in the message.
    """
    if not forecast_frames:
        return
    available = next(iter(forecast_frames.values())).columns
    missing = [column for column in columns if column not in available]
    if missing:
        raise ForecastTierLacksColumns(
            f"{purpose} needs {missing}, the forecast tier carries {list(available)}. Either the tier gains "
            f"the columns, or an analysis-only grid sets forecast_gap_tier and forecast_gap_columns to columns "
            f"the tier has")


def outage_hours(reporting_count: pd.Series, median_window_hours: int = OUTAGE_MEDIAN_WINDOW_HOURS,
                 min_periods: int = OUTAGE_MEDIAN_MIN_PERIODS,
                 reporting_share: float = OUTAGE_REPORTING_SHARE) -> pd.Series:
    """True where the reporting meter count fell below `reporting_share` of its trailing median.

    Same detector as `build_admitted_communities.py`: hours before the first full median and hours
    without a count are not outages, a null hour is charged to the null truth check instead.
    """
    trailing_median = reporting_count.rolling(median_window_hours, min_periods=min_periods).median()
    share = reporting_count / trailing_median
    return (share < reporting_share).fillna(False).astype(bool)


def horizon_contains_outage(outage: np.ndarray, start_position: int, horizon_hours: int) -> bool:
    """Whether any of the `horizon_hours` rows from `start_position` on is an outage hour."""
    return bool(np.asarray(outage[start_position:start_position + horizon_hours]).any())


def null_weather_hours(frame: pd.DataFrame, weather_columns: list[str]) -> np.ndarray:
    """Per row of `frame`, True where any of the weather columns is null."""
    return frame[list(weather_columns)].isna().any(axis=1).to_numpy()


def null_weather_origins(origins: pd.DatetimeIndex, time_index: pd.DatetimeIndex, null_hours: np.ndarray,
                         horizon_hours: int, feature_lookback_hours: int) -> set:
    """Origins whose horizon carries a null analysis weather hour, directly or through a feature.

    The check is on the **analysis** weather before any tier splice and uses the grid wide feature lookback,
    so the forecast tiers, whose own values would overwrite the null hours of lead days 2 and 3, and arms with
    shorter feature lookbacks drop exactly the same origins. A null hour in the training rows is not an origin
    criterion: those rows are dropped from the fit instead.
    """
    gaps = set()
    for origin in origins:
        position = time_index.get_indexer([origin.tz_convert("UTC")])[0]
        if position < 0:
            continue
        start = max(0, position - int(feature_lookback_hours))
        if null_hours[start:position + horizon_hours].any():
            gaps.add(origin)
    return gaps


def forecast_covers(forecast_frame: pd.DataFrame | None, times: pd.DatetimeIndex, weather_columns: list[str]) -> bool:
    """True when the forecast frame has every requested timestamp with a finite value in every weather column"""
    if forecast_frame is None or not times.isin(forecast_frame.index).all():
        return False
    return bool(forecast_frame.loc[times, list(weather_columns)].notna().all().all())


def forecast_gap_origins(origins: pd.DatetimeIndex, forecast_frames: dict[pd.Timestamp, pd.DataFrame],
                         issue_for_origin, spliced_times_for_origin, weather_columns: list[str]) -> set:
    """Origins whose issue has no forecast covering the spliced hours; dropped from every tier and arm"""
    gaps = set()
    for origin in origins:
        times = spliced_times_for_origin(origin)
        if times is None:
            continue
        if not forecast_covers(forecast_frames.get(issue_for_origin(origin)), times, weather_columns):
            gaps.add(origin)
    return gaps
