"""The radiation convention of the INCA analysis, measured against the TAWES stations.

GeoSphere documents INCA global radiation (GL) only as "global radiation, W m-2", hourly. Two independent
measurements decide whether a value stamped t is the state at t or a mean over an hour:
1. centroid shift against the astronomical clear-sky curve on clear days: an hourly mean stamped at the interval end
   lies about +30 min late, one stamped at the interval start about -30 min, an instantaneous value or a centred
   mean about 0;
2. at sites within `max_distance_km` of a TAWES station, the correlation of INCA GL(t) with four windows of the
   station's 10-min series: the instant t, and the means over (t-1h, t], (t-30min, t+30min] and (t, t+1h]. The
   best matching window names the convention.
"""

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.weather_study.tawes import clear_sky_ghi

WINDOWS = {"instant_t": None, "mean_end_t": (-60, 0), "mean_centred_t": (-30, 30), "mean_start_t": (0, 60)}
CENTROID_CONVENTION_MINUTES = 15


def hourly_centroid_shift(series: pd.Series, lat: float, lon: float, min_daylight_hours: int = 8,
                          max_cv: float = 0.15) -> dict:
    """Median over clear days of the centroid difference (measured vs clear sky at the stamps), in minutes"""
    series = series.astype(float).sort_index()
    clear = pd.Series(clear_sky_ghi(series.index, lat, lon), index=series.index)
    # a clear day is clear under any of the three conventions: the ratio is taken against the clear-sky instant,
    # the clear-sky mean ending at the stamp and the one starting at it, and the smoothest of them decides
    sub_steps = [pd.Timedelta(minutes=m) for m in range(5, 60, 10)]
    end_mean = np.mean([clear_sky_ghi(series.index - step, lat, lon) for step in sub_steps], axis=0)
    start_mean = np.mean([clear_sky_ghi(series.index + step, lat, lon) for step in sub_steps], axis=0)
    candidates = {"instant": clear, "end": pd.Series(end_mean, index=series.index),
                  "start": pd.Series(start_mean, index=series.index)}
    shifts = []
    for _, day in series.groupby(series.index.floor("D")):
        sky = clear.loc[day.index]
        daylight = sky > 100
        if daylight.sum() < min_daylight_hours or day[daylight].isna().any():
            continue
        ratios = [day[daylight] / candidate.loc[day.index][daylight] for candidate in candidates.values()]
        if not any(0.75 <= r.mean() <= 1.2 and r.std() / r.mean() <= max_cv for r in ratios):
            continue
        minutes = (day.index - day.index[0]).total_seconds().to_numpy() / 60
        measured, model = day.fillna(0).clip(lower=0).to_numpy(), sky.to_numpy()
        shifts.append(float((minutes * measured).sum() / measured.sum() - (minutes * model).sum() / model.sum()))
    return dict(n_clear_days=len(shifts), median_shift_minutes=float(np.median(shifts)) if shifts else np.nan)


def station_windows(ten_minute: pd.DataFrame, hours: pd.DatetimeIndex) -> pd.DataFrame:
    """The four candidate windows of a station's 10-min `cglo` (interval-end stamps) for each hour stamp t; a mean
    needs all six 10-min intervals of its window"""
    values = ten_minute.drop_duplicates("time").set_index("time")["cglo"].astype(float).sort_index()
    out = pd.DataFrame(index=hours)
    out["instant_t"] = values.reindex(hours)
    for name, (begin, end) in [(n, w) for n, w in WINDOWS.items() if w is not None]:
        # 10-min interval-end stamps whose intervals tile (t+begin, t+end]
        offsets = [pd.Timedelta(minutes=m) for m in range(begin + 10, end + 1, 10)]
        stacked = np.column_stack([values.reindex(hours + offset).to_numpy() for offset in offsets])
        out[name] = stacked.mean(axis=1)
    return out


def window_correlations(inca: pd.Series, windows: pd.DataFrame, daylight: pd.Series) -> dict:
    """Correlation and RMSE of INCA GL against each station window over the daylight hours where all are present"""
    joined = windows.join(inca.rename("inca")).loc[daylight.reindex(windows.index, fill_value=False).to_numpy()]
    joined = joined.dropna()
    result = dict(n_hours=len(joined))
    for name in WINDOWS:
        result[f"corr_{name}"] = float(np.corrcoef(joined["inca"], joined[name])[0, 1]) if len(joined) > 2 else np.nan
        squared_error = (joined["inca"] - joined[name]) ** 2
        result[f"rmse_{name}"] = float(np.sqrt(squared_error.mean())) if len(joined) else np.nan
    return result


def convention_from_centroid(median_shift_minutes: float) -> str:
    """Convention label of a median centroid shift: `mean_end_t` above +`CENTROID_CONVENTION_MINUTES`,
    `mean_start_t` below its negative, else `instant_or_centred_t`; raises ValueError when the shift is not finite."""
    if not np.isfinite(median_shift_minutes):
        raise ValueError("no clear day: the convention cannot be measured")
    if median_shift_minutes > CENTROID_CONVENTION_MINUTES:
        return "mean_end_t"
    if median_shift_minutes < -CENTROID_CONVENTION_MINUTES:
        return "mean_start_t"
    return "instant_or_centred_t"
