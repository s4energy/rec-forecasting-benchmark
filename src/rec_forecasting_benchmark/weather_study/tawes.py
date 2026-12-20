"""GeoSphere station series (TAWES network, dataset `klima-v2-10min`) as the reference independent of INCA.

Parameters: `cglo` = global radiation, calibrated, 10-min mean (W/m²); `tl` = air temperature 2 m, 10-min measured
value (°C); `*_flag` = quality code (0 unchecked, 10-12 automatically checked, 20-22 manually checked).

Hourly convention written to disk (`time_utc` = interval end, as the NWP radiation after de-accumulation):
- `ghi`: mean of the six 10-min `cglo` values of the hour (H-1h, H], only if all six are present (`ghi_n` = 6),
  else NaN. Which six stamps belong to the hour depends on whether a 10-min stamp marks the start or the end of
  its interval; `stamp_offset_minutes` measures that against the astronomical clear-sky curve, and
  `hour_end_of_stamps` applies it.
- `t2m`: the 10-min measured value at stamp H (instantaneous, like NWP `2t` and INCA T2M); `t2m_hour_mean` is
  the mean of the six values of the hour, again only with all six present.
"""

import io

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.weather_study.common import haversine_km

DATASET = "klima-v2-10min"
BASE = f"https://dataset.api.hub.geosphere.at/v1/station/historical/{DATASET}"
PARAMETERS = ["cglo", "cglo_flag", "tl", "tl_flag"]
CHECKED_FLAGS = {10, 11, 12, 20, 21, 22}
VALUES_PER_HOUR = 6
CLEAR_RATIO_RANGE = (0.8, 1.15)
CLEAR_RATIO_MAX_CV = 0.12
CLEAR_DAY_MIN_CLEAR_SKY = 100.0


def radiation_stations(metadata: dict, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Stations with a pyranometer whose validity spans [start, end). An INDIVIDUAL station with a `group_id` is a
    part of the COMBINED series of that group and serves the same values, so only the combined one is kept."""
    stations = pd.DataFrame(metadata["stations"])
    stations["valid_from"] = pd.to_datetime(stations["valid_from"], utc=True)
    stations["valid_to"] = pd.to_datetime(stations["valid_to"], utc=True)
    grouped_part = stations["group_id"].notna() if "group_id" in stations else False
    keep = stations["has_global_radiation"].astype(bool) & (stations["valid_from"] <= start) \
        & (stations["valid_to"] >= end) & ~grouped_part
    chosen = stations.loc[keep, ["id", "name", "state", "lat", "lon", "altitude"]].rename(
        columns={"id": "station_id", "name": "station_name", "altitude": "station_altitude_m"})
    chosen["station_id"] = chosen["station_id"].astype(str)
    return chosen.reset_index(drop=True)


def nearest_candidates(sites: pd.DataFrame, stations: pd.DataFrame, k: int) -> pd.DataFrame:
    """The k nearest stations per site (great-circle distance), rank 1 = nearest"""
    rows = []
    for site in sites.itertuples():
        distance = haversine_km(site.lat, site.lon, stations["lat"], stations["lon"])
        order = np.argsort(distance, kind="stable")[:k]
        for rank, position in enumerate(order, start=1):
            station = stations.iloc[position]
            rows.append(dict(site=site.site, station_id=station["station_id"], rank=rank,
                             distance_km=round(float(distance[position]), 3), station_name=station["station_name"],
                             station_lat=float(station["lat"]), station_lon=float(station["lon"]),
                             station_altitude_m=float(station["station_altitude_m"])))
    return pd.DataFrame(rows)


def request_url(station_id: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    """CSV request URL of the `PARAMETERS` of one station between `start` and `end` (UTC)."""
    query = "&".join(f"parameters={p}" for p in PARAMETERS)
    return (f"{BASE}?{query}&station_ids={station_id}&start={start.strftime('%Y-%m-%dT%H:%M')}"
            f"&end={end.strftime('%Y-%m-%dT%H:%M')}&output_format=csv")


def parse_response(text: str) -> pd.DataFrame:
    """The CSV answer as a frame with `time` in UTC and `station` as string; raises KeyError when a parameter is
    missing."""
    frame = pd.read_csv(io.StringIO(text))
    missing = [p for p in PARAMETERS if p not in frame.columns]
    if missing:
        raise KeyError(f"the API answer lacks {missing}; header {list(frame.columns)}")
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame["station"] = frame["station"].astype(str)
    return frame


def clear_sky_ghi(times: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Haurwitz clear-sky GHI from the astronomical zenith (pvlib); shape only, used for timing and day selection"""
    import pvlib

    position = pvlib.solarposition.get_solarposition(times, lat, lon)
    return pvlib.clearsky.haurwitz(position["apparent_zenith"])["ghi"].to_numpy()


def stamp_offset_minutes(frame: pd.DataFrame, lat: float, lon: float) -> dict:
    """Median over clear days of centroid(time weighted by measured cglo) - centroid(time weighted by clear sky at
    the stamps). An interval-end stamp shifts the measured curve later by half an interval: ~ +5 min; interval
    start: ~ -5 min; centred or instantaneous: ~ 0."""
    series = frame.set_index("time")["cglo"].astype(float).sort_index()
    clear = pd.Series(clear_sky_ghi(series.index, lat, lon), index=series.index)
    shifts = []
    for _, day in series.groupby(series.index.floor("D")):
        sky = clear.loc[day.index]
        daylight = sky > CLEAR_DAY_MIN_CLEAR_SKY
        if daylight.sum() < 36 or day[daylight].isna().any():
            continue
        ratio = day[daylight] / sky[daylight]
        if not (CLEAR_RATIO_RANGE[0] <= ratio.mean() <= CLEAR_RATIO_RANGE[1]) or ratio.std() / ratio.mean() > \
                CLEAR_RATIO_MAX_CV:
            continue
        minutes = (day.index - day.index[0]).total_seconds().to_numpy() / 60
        measured, model = day.fillna(0).to_numpy(), sky.to_numpy()
        shifts.append(float((minutes * measured).sum() / measured.sum() - (minutes * model).sum() / model.sum()))
    return dict(n_clear_days=len(shifts), median_shift_minutes=float(np.median(shifts)) if shifts else np.nan,
                iqr_shift_minutes=float(np.subtract(*np.percentile(shifts, [75, 25]))) if shifts else np.nan)


def convention_from_shift(median_shift_minutes: float) -> str:
    """Stamp convention of a median 10-min centroid shift: `interval_end` above +2.5 min, `interval_start` below
    -2.5 min, else `centred`; raises ValueError when the shift is not finite."""
    if not np.isfinite(median_shift_minutes):
        raise ValueError("no clear day: the stamp convention cannot be measured")
    if median_shift_minutes > 2.5:
        return "interval_end"
    if median_shift_minutes < -2.5:
        return "interval_start"
    return "centred"


def hour_end_of_stamps(stamps: pd.Series, convention: str) -> pd.Series:
    """The interval-end hour H whose window (H-1h, H] a 10-min value belongs to"""
    if convention == "interval_end":
        return stamps.dt.ceil("h")
    if convention == "interval_start":
        return stamps.dt.floor("h") + pd.Timedelta(hours=1)
    if convention == "centred":
        return (stamps - pd.Timedelta(minutes=5)).dt.floor("h") + pd.Timedelta(hours=1)
    raise ValueError(f"unknown convention {convention}")


def hourly_series(frame: pd.DataFrame, convention: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """10-min rows of one station -> one row per interval-end hour in (start, end], NaN where incomplete"""
    frame = frame.sort_values("time").drop_duplicates("time")
    hours = hour_end_of_stamps(frame["time"], convention)
    checked = frame["cglo_flag"].isin(CHECKED_FLAGS) & frame["cglo"].notna()
    grouped = pd.DataFrame({"hour": hours, "cglo": frame["cglo"].astype(float), "checked": checked,
                            "tl": frame["tl"].astype(float)}).groupby("hour")
    index = pd.date_range(start + pd.Timedelta(hours=1), end, freq="h", tz="UTC", name="time_utc")
    out = pd.DataFrame(index=index)
    out["ghi_n"] = grouped["cglo"].count().reindex(index).fillna(0).astype("int8")
    out["ghi"] = grouped["cglo"].mean().reindex(index).where(out["ghi_n"] == VALUES_PER_HOUR)
    out["ghi_n_checked"] = grouped["checked"].sum().reindex(index).fillna(0).astype("int8")
    at_stamp = frame.set_index("time")
    out["t2m"] = at_stamp["tl"].astype(float).reindex(index)
    out["t2m_flag"] = at_stamp["tl_flag"].reindex(index).astype("Int16")
    t2m_n = grouped["tl"].count().reindex(index).fillna(0)
    out["t2m_hour_mean"] = grouped["tl"].mean().reindex(index).where(t2m_n == VALUES_PER_HOUR)
    return out.reset_index()


def choose_stations(candidates: pd.DataFrame, coverage: pd.DataFrame, minimum_coverage: float) -> pd.DataFrame:
    """Per site the nearest candidate whose hourly GHI coverage reaches the minimum; if none does, the one with the
    highest coverage, flagged `below_minimum`"""
    merged = candidates.merge(coverage, on="station_id", how="left")
    merged["ghi_coverage"] = merged["ghi_coverage"].fillna(0.0)
    chosen = []
    for _, group in merged.sort_values(["site", "rank"]).groupby("site"):
        passing = group[group["ghi_coverage"] >= minimum_coverage]
        row = (passing.iloc[0] if len(passing) else group.sort_values(["ghi_coverage", "rank"],
                                                                       ascending=[False, True]).iloc[0]).copy()
        row["below_minimum"] = not len(passing)
        chosen.append(row)
    return pd.DataFrame(chosen).reset_index(drop=True)
