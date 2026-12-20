"""Which origins see analysis-weather values that the gap repair filled with observations made after the issue time.

The repair (`weather_repair.repair_hourly_weather`) interpolates between anchors on both sides of a gap. For an
origin whose input window ends at the issue time, a filled hour before the issue is only causal if the repair of the
series cut at the issue time gives the same value. This module compares the two per origin.
"""

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run.cell_runner import select_forecast_issue
from rec_forecasting_benchmark.benchmark.run.weather_repair import repair_hourly_weather

WEATHER_COLUMNS = ("temp", "grad")


def origins_with_post_issue_fill(raw_weather: pd.DataFrame, lat: float, lon: float, origins: pd.DatetimeIndex,
                                 timezone: str = "Europe/Vienna", issue_local_hour: int = 3,
                                 context_hours: int = 2048, weather_columns=WEATHER_COLUMNS) -> pd.DataFrame:
    """One row per origin whose pre-issue input window differs between full-series and issue-time-cut repair.

    Columns: origin, issue, n_hours_changed, first_changed, last_changed, max_abs_difference, columns_changed.
    Origins whose window holds no missing value are skipped without a repair (nothing can differ).
    """
    raw = raw_weather.sort_values("time").reset_index(drop=True)
    full = repair_hourly_weather(raw, lat, lon)[0].set_index("time")
    rows = []
    for origin in origins:
        issue = select_forecast_issue(origin, timezone, issue_local_hour)
        window_start = origin.tz_convert("UTC") - pd.Timedelta(hours=context_hours)
        in_window = (raw["time"] >= window_start) & (raw["time"] < issue)
        window_hours = pd.date_range(window_start.ceil("h"), issue - pd.Timedelta(hours=1), freq="h")
        present = raw.loc[in_window].set_index("time").reindex(window_hours)
        if not present[list(weather_columns)].isna().any(axis=None):
            continue
        causal = repair_hourly_weather(raw[raw["time"] < issue].reset_index(drop=True), lat, lon)[0].set_index("time")
        full_values = full.reindex(window_hours)[list(weather_columns)].to_numpy(float)
        causal_values = causal.reindex(window_hours)[list(weather_columns)].to_numpy(float)
        differs = ~np.isclose(full_values, causal_values, equal_nan=True)
        if not differs.any():
            continue
        changed_hours = window_hours[differs.any(axis=1)]
        with np.errstate(invalid="ignore"):
            difference = np.abs(full_values - causal_values)
        rows.append(dict(origin=origin, issue=issue, n_hours_changed=int(differs.any(axis=1).sum()),
                         first_changed=changed_hours.min(), last_changed=changed_hours.max(),
                         max_abs_difference=float(np.nanmax(difference)) if np.isfinite(difference).any() else np.nan,
                         columns_changed=",".join(c for c, d in zip(weather_columns, differs.any(axis=0)) if d)))
    return pd.DataFrame(rows, columns=["origin", "issue", "n_hours_changed", "first_changed", "last_changed",
                                       "max_abs_difference", "columns_changed"])
