"""Compares the 18 UTC AIFS run of D-1 with the 12 UTC run the benchmark uses, as weather input against INCA.

Both runs are compared against the INCA analysis on the 6-hourly step grid they share (valid 00, 06, 12, 18 UTC),
for the valid times of lead hours 24-71. Radiation is the mean
irradiance over the 6 hours ending at the valid time (accumulation difference / 21600 s; INCA: trapezoid of the hourly
values), temperature the value at the valid time. The same truth serves both runs, so the comparison is paired.
No model is run: this measures the weather input only.
"""

import numpy as np
import pandas as pd

SECONDS_PER_WINDOW = 6 * 3600
KELVIN_OFFSET = 273.15


def window_values_from_run(run: pd.DataFrame) -> pd.DataFrame:
    """Long frame (site, valid_time, step_hours, channel in {temp, grad}, value; grad accumulated J m-2, temp degC)
    -> (site, valid_time, channel, value) with grad as mean W m-2 over the 6 h ending at valid_time."""
    temperature = run[run["channel"] == "temp"][["site", "valid_time", "value"]].assign(channel="temp")
    radiation = run[run["channel"] == "grad"].sort_values(["site", "step_hours"])
    radiation = radiation.assign(previous_step=radiation.groupby("site")["step_hours"].shift(),
                                 previous_value=radiation.groupby("site")["value"].shift())
    radiation = radiation[(radiation["step_hours"] - radiation["previous_step"]) == 6]
    radiation = radiation.assign(value=(radiation["value"] - radiation["previous_value"]) / SECONDS_PER_WINDOW,
                                 channel="grad")[["site", "valid_time", "value", "channel"]]
    return pd.concat([temperature, radiation], ignore_index=True)


def weather_study_run_to_long(weather_study_run: pd.DataFrame, sampling: str = "nearest",
                              keep_provenance: bool = False) -> pd.DataFrame:
    """Weather-study raw run (site 'lat_lon', var ghi/t2m, lead_h, K) -> long layout of the benchmark's AIFS archive.

    Output columns site ('lat,lon'), valid_time (UTC), step_hours (int), channel (temp degC / grad accumulated
    J m-2), value. With keep_provenance the columns run_time (UTC, init_utc of the run), units and published_utc
    (UTC) are appended, as the forecast tier builder reads them.
    """
    run = weather_study_run[weather_study_run["sampling"] == sampling]
    channel = run["var"].map({"ghi": "grad", "t2m": "temp"})
    value = np.where(channel == "temp", run["value"] - KELVIN_OFFSET, run["value"])
    long = pd.DataFrame(dict(site=run["site"].str.replace("_", ",", regex=False), valid_time=run["valid_utc"],
                             step_hours=run["lead_h"].astype(int), channel=channel, value=value.astype(float)))
    if keep_provenance:
        long = long.assign(run_time=run["init_utc"], units=np.where(channel == "temp", "degree_Celsius", "J m**-2"),
                           published_utc=run["published_utc"])
    return long


def inca_window_truth(inca_hourly: pd.DataFrame, valid_times: pd.DatetimeIndex) -> pd.DataFrame:
    """INCA (time, temp, grad) -> temp at each valid time, grad as the trapezoid mean over the 6 h ending there."""
    series = inca_hourly.set_index("time").sort_index()
    rows = []
    for valid_time in valid_times:
        hours = pd.date_range(valid_time - pd.Timedelta(hours=6), valid_time, freq="h")
        radiation = series["grad"].reindex(hours).to_numpy(float)
        weights = np.array([0.5, 1, 1, 1, 1, 1, 0.5]) / 6.0
        mean_radiation = float(np.dot(weights, radiation)) if np.isfinite(radiation).all() else np.nan
        temperature = series["temp"].reindex([valid_time]).to_numpy(float)[0]
        rows += [dict(valid_time=valid_time, channel="grad", truth=mean_radiation),
                 dict(valid_time=valid_time, channel="temp", truth=temperature)]
    return pd.DataFrame(rows)


def lead_window_valid_times(origin_local_date: pd.Timestamp, timezone: str = "Europe/Vienna") -> pd.DatetimeIndex:
    """UTC valid times of the 6-hourly grid after local midnight of the day after `origin_local_date`, up to and
    including local midnight three days after it: the 6 h windows that cover lead hours 24-71."""
    start = (pd.Timestamp(origin_local_date) + pd.Timedelta(days=1)).tz_localize(timezone).tz_convert("UTC")
    end = (pd.Timestamp(origin_local_date) + pd.Timedelta(days=3)).tz_localize(timezone).tz_convert("UTC")
    grid = pd.date_range(start.ceil("6h"), end, freq="6h")
    return grid[(grid > start) & (grid <= end)]


def paired_errors(run_12: pd.DataFrame, run_18: pd.DataFrame, truth_by_site: dict, valid_times: pd.DatetimeIndex
                  ) -> pd.DataFrame:
    """Rows (site, valid_time, channel, truth, value_12, value_18) where both runs and the truth have a value."""
    windows_12 = window_values_from_run(run_12).rename(columns={"value": "value_12"})
    windows_18 = window_values_from_run(run_18).rename(columns={"value": "value_18"})
    paired = windows_12.merge(windows_18, on=["site", "valid_time", "channel"])
    paired = paired[paired["valid_time"].isin(valid_times)]
    frames = []
    for site, group in paired.groupby("site"):
        truth = truth_by_site[site]
        frames.append(group.merge(truth, on=["valid_time", "channel"]))
    if not frames:
        return pd.DataFrame(columns=["site", "valid_time", "channel", "value_12", "value_18", "truth"])
    return pd.concat(frames, ignore_index=True).dropna(subset=["value_12", "value_18", "truth"])


def summarise(paired: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """n, MAE and mean bias of the 12 UTC and the 18 UTC run against the truth per group of `by`, and the MAE ratio
    18 UTC to 12 UTC."""
    errors = paired.assign(abs_12=(paired["value_12"] - paired["truth"]).abs(),
                           abs_18=(paired["value_18"] - paired["truth"]).abs(),
                           bias_12=paired["value_12"] - paired["truth"], bias_18=paired["value_18"] - paired["truth"])
    summary = errors.groupby(by).agg(n=("abs_12", "size"), mae_12=("abs_12", "mean"), mae_18=("abs_18", "mean"),
                                     bias_12=("bias_12", "mean"), bias_18=("bias_18", "mean")).reset_index()
    return summary.assign(mae_ratio_18_to_12=summary["mae_18"] / summary["mae_12"])
