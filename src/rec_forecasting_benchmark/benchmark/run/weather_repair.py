"""Fills the holes of the INCA analysis archive, once, before any arm sees the weather.

The `inca-v1-1h-1km` archive is not gap free, and a re-fetch returns the same nulls. Unfilled, a gap
would drop origins for the direct arms (they refuse a fit frame whose hourly grid has a hole) and keep
them for the others, so the arms would no longer be compared on one sample. The repair therefore runs
in the loader, identically for every arm, tier, seed and community.

Two methods:

- **temperature** by linear interpolation in time;
- **radiation** by interpolating the **clear sky index** between hours of high sun and multiplying
  it back by the clear sky irradiance of the actual sun position, so the diurnal ramp stays where the
  sun puts it. Night hours inside a gap get a zero.

Precipitation (`precipitation`, INCA `RR`, an hourly sum) is never filled. Its null hours stay null and
drop the origins that touch them, like a gap longer than `max_gap_hours`.

Every touched hour is marked in `weather_repaired`; the report counts the filled hours per column. Gaps longer than
`max_gap_hours` are left null, and the origins that touch them are dropped.
"""

import logging

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.data_preprocessing.clear_sky import get_clear_sky_irradiance

LOGGER = logging.getLogger("benchmark.run.weather_repair")

TIME_COLUMN = "time"
RADIATION_COLUMN = "grad"
REPAIRED_FLAG_COLUMN = "weather_repaired"
ANCHOR_CLEAR_SKY_IRRADIANCE = 100.0
MAX_CLEAR_SKY_INDEX = 1.2
MAX_GAP_HOURS = 48
NO_FILL_COLUMNS = ("precipitation",)


def repair_hourly_weather(weather: pd.DataFrame, lat: float, lon: float,
                          radiation_column: str = RADIATION_COLUMN,
                          max_gap_hours: int = MAX_GAP_HOURS) -> tuple[pd.DataFrame, dict]:
    """Returns the weather on a gap free hourly grid plus a report of what was filled.

    The frame comes back with the same columns, a `weather_repaired` boolean marking every hour
    whose value was invented, and any hour of the hourly span that the input did not carry at all.
    """
    if TIME_COLUMN not in weather.columns:
        raise KeyError(f"weather frame needs a '{TIME_COLUMN}' column, has {list(weather.columns)}")

    frame = weather.drop_duplicates(TIME_COLUMN).sort_values(TIME_COLUMN).set_index(TIME_COLUMN)
    hours = pd.date_range(frame.index.min(), frame.index.max(), freq="h", tz=frame.index.tz)
    absent_hours = int(len(hours) - len(frame.index.intersection(hours)))
    frame = frame.reindex(hours)
    frame.index.name = TIME_COLUMN

    value_columns = [column for column in frame.columns
                     if column != REPAIRED_FLAG_COLUMN and pd.api.types.is_numeric_dtype(frame[column])]
    missing_before = frame[value_columns].isna()

    for column in value_columns:
        if column in NO_FILL_COLUMNS:
            continue
        fillable = _fillable(frame[column], max_gap_hours)
        if column == radiation_column:
            frame[column] = _fill_radiation(frame[column], lat, lon, fillable)
        else:
            frame[column] = _fill_linear(frame[column], fillable)

    filled = missing_before & frame[value_columns].notna()
    frame[REPAIRED_FLAG_COLUMN] = filled.any(axis=1)

    report = {
        "hours": int(len(frame)),
        "absent_hours": absent_hours,
        "missing_before": {column: int(missing_before[column].sum()) for column in value_columns},
        "filled": {column: int(filled[column].sum()) for column in value_columns},
        "still_missing": {column: int(frame[column].isna().sum()) for column in value_columns},
        "repaired_hours": int(frame[REPAIRED_FLAG_COLUMN].sum()),
        "max_gap_hours": max_gap_hours,
    }
    if report["repaired_hours"]:
        LOGGER.info("weather repair at %.4f,%.4f: %d hours filled %s, %s still missing",
                    lat, lon, report["repaired_hours"], report["filled"], report["still_missing"])
    return frame.reset_index(), report


def _fillable(series: pd.Series, max_gap_hours: int) -> pd.Series:
    """Missing hours that sit in a run of at most `max_gap_hours` and have an observation on both sides.

    Length is counted on the calendar, not on the hours a particular method would use, so every
    column of a frame is repaired over exactly the same hours.
    """
    missing = series.isna()
    if not missing.any():
        return missing
    run = (missing != missing.shift()).cumsum()
    lengths = missing.groupby(run).transform("sum")
    inside = missing.copy()
    inside.iloc[:] = series.ffill().notna() & series.bfill().notna()
    return missing & inside & (lengths <= max_gap_hours)


def _fill_linear(series: pd.Series, fillable: pd.Series) -> pd.Series:
    """Linear in time, written only into the hours the gap rule allows"""
    interpolated = series.interpolate(method="time", limit_area="inside")
    filled = series.copy()
    filled[fillable] = interpolated[fillable]
    return filled


def _fill_radiation(series: pd.Series, lat: float, lon: float, fillable: pd.Series) -> pd.Series:
    """Interpolates the clear sky index between hours of high sun and maps it back onto the gap.

    Only hours whose clear sky irradiance exceeds `ANCHOR_CLEAR_SKY_IRRADIANCE` anchor the
    interpolation. Around sunrise and sunset the Ineichen model underestimates the measurement
    badly - the index reaches values far above 1 at the last hour before dusk - and letting such
    an hour anchor a gap that spans a night produces midday values far above clear sky. Between the
    anchors the index carries no diurnal shape of its own, so interpolating it is as close as one
    gets to "the cloud cover stayed roughly as it was", and multiplying it back by the clear sky
    irradiance of the actual sun position restores the shape of the day.

    The interpolated index is clipped to `MAX_CLEAR_SKY_INDEX`: values above one are physically real
    under cloud enhancement, but an invented hour has no business claiming one. Observed hours are
    never touched, so the clip cannot move a measurement.
    """
    clear_sky = get_clear_sky_irradiance(series.index, f"{lat},{lon}")
    filled = series.copy()

    dark = fillable & (clear_sky <= 0)
    filled[dark] = 0.0
    to_fill = fillable & ~dark
    if not to_fill.any():
        return filled

    anchors = (clear_sky > ANCHOR_CLEAR_SKY_IRRADIANCE) & series.notna()
    if anchors.sum() < 2:
        LOGGER.warning("radiation gap left unfilled: %d usable anchors", int(anchors.sum()))
        return filled

    index = (series[anchors] / clear_sky[anchors]).clip(lower=0.0, upper=MAX_CLEAR_SKY_INDEX)
    interpolated = (index.reindex(series.index).interpolate(method="time", limit_area="inside")
                    .clip(lower=0.0, upper=MAX_CLEAR_SKY_INDEX))
    filled[to_fill] = (interpolated * clear_sky)[to_fill].clip(lower=0.0)
    return filled.replace([np.inf, -np.inf], np.nan)
