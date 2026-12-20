"""Which forecast weather? The four open NWP products of the weather-study archive (AIFS Single, IFS HRES,
GEFS mean and GFS), turned into the benchmark's hourly forecast tier by the paper's own processing and scored
against INCA.

The paper feeds its models the 12z AIFS run of D-1, six-hourly, made hourly by the clear-sky shape
(radiation) and a climatological diurnal envelope plus a trailing 30-day bias correction (temperature;
`nwp_forecast_tier`, `benchmark.run.forecast_postprocessing`). The question here is whether another open
product, processed the same way, would have been better. So every product goes through the same steps:

- radiation: window means (`weather_study.radiation.interval_mean_flux`) spread over the hours of each
  window with the clear-sky shape, the hourly row at t describing the state at t
  (`window_flux_to_hourly`, identical to `nwp_forecast_tier.distribute_step_flux` for 6 h windows);
- temperature: the envelope interpolation between native samples, then the per-issue bias offset of
  `rolling_bias_by_issue`. The raw variant interpolates linearly and skips the offset.

Run choice per issue (03:00 local on the issue day): the newest run whose used steps were all published by the
issue. If the newest run is not yet published at the issue, the next older published run is used; a run with a missing
step leaves the issue empty for that product, and no older run is substituted for it. The written aifs18 tier
instead leaves not-yet-published days out, so its bias history and offsets differ after such days.
The paper's own 12z tier is read from its files, not rebuilt.
"""

import pathlib

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run.forecast_postprocessing import (
    apply_bias_correction,
    interpolate_with_diurnal_shape,
    rolling_bias_by_issue,
)
from rec_forecasting_benchmark.benchmark.run.weather_repair import repair_hourly_weather
from rec_forecasting_benchmark.data_preprocessing.clear_sky import (MINIMUM_CLEAR_SKY_IRRADIANCE,
                                                                    get_clear_sky_irradiance)
from rec_forecasting_benchmark.nwp_forecast_tier import (FRAME_ROWS, FRAME_START_HOUR_UTC, ISSUE_HOUR_LOCAL,
                                                         LOCAL_TIMEZONE)
from rec_forecasting_benchmark.weather_study import radiation

SAMPLING = "nearest"
# radiation family as in `weather_study.nwp_raw.PRODUCTS`; that module needs eccodes, which scoring does not
FAMILIES = {"aifs_single": "ecmwf", "ifs_hres": "ecmwf", "gefs_mean": "noaa", "gfs": "noaa"}
LATEST_PUBLIC_PRODUCTS = tuple(FAMILIES)
CLEAR_SKY_STEP = "10min"
NEGATIVE_FLUX_TOLERANCE = 1.0
MODEL_CHANGE = pd.Timestamp("2026-05-12", tz="UTC")
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
           9: "SON", 10: "SON", 11: "SON"}


def issue_time_of_day(day: pd.Timestamp, tz: str = LOCAL_TIMEZONE) -> pd.Timestamp:
    """03:00 local (Europe/Vienna) on the issue day `day`, as a UTC timestamp"""
    return (pd.Timestamp(pd.Timestamp(day).date()) + pd.Timedelta(hours=ISSUE_HOUR_LOCAL)).tz_localize(tz).tz_convert("UTC")


def frame_index(issue_time: pd.Timestamp, tz: str = LOCAL_TIMEZONE) -> pd.DatetimeIndex:
    """The tier's 50 hourly rows: 22:00 UTC of D-1 onwards"""
    issue_day = pd.Timestamp(issue_time.tz_convert(tz).date())
    start = (issue_day - pd.Timedelta(days=1) + pd.Timedelta(hours=FRAME_START_HOUR_UTC)).tz_localize("UTC")
    return pd.date_range(start, periods=FRAME_ROWS, freq="h", name="time")


def scored_hours(issue_time: pd.Timestamp, tz: str = LOCAL_TIMEZONE) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC bounds [start, end) of the scored hours: local midnight of the issue day up to, excluding, local
    midnight two days later (lead hours 24-71 of the benchmark horizon)"""
    issue_day = pd.Timestamp(issue_time.tz_convert(tz).date())
    start = issue_day.tz_localize(tz).tz_convert("UTC")
    end = (issue_day + pd.Timedelta(days=2)).tz_localize(tz).tz_convert("UTC")
    return start, end


class ClearSky:
    """Clear-sky irradiance of one site on a 10-min grid; window means by cumulative sums"""

    def __init__(self, lat_lon: str, start: pd.Timestamp, end: pd.Timestamp):
        self.index = pd.date_range(pd.Timestamp(start).floor("D"), pd.Timestamp(end).ceil("D"),
                                   freq=CLEAR_SKY_STEP, tz="UTC")
        self.values = get_clear_sky_irradiance(self.index, lat_lon).to_numpy(dtype=float)
        self.cumulative = np.concatenate([[0.0], np.cumsum(self.values)])

    def position(self, times) -> np.ndarray:
        """Positions of `times` (UTC) on the 10-min grid; raises KeyError for a time off the grid."""
        positions = self.index.get_indexer(pd.DatetimeIndex(times))
        if (positions < 0).any():
            raise KeyError("time outside the clear-sky grid or off the 10-min step")
        return positions

    def at(self, times) -> np.ndarray:
        """Clear-sky irradiance (W m-2) at `times`."""
        return self.values[self.position(times)]

    def window_mean(self, ends, width_hours) -> np.ndarray:
        """Mean over [end - width, end], both ends included, as `nwp_forecast_tier.step_window_clear_sky_mean`"""
        ends = pd.DatetimeIndex(ends)
        last = self.position(ends)
        first = self.position(ends - pd.to_timedelta(np.asarray(width_hours, dtype=float), unit="h"))
        return (self.cumulative[last + 1] - self.cumulative[first]) / (last - first + 1)


def window_flux_to_hourly(windows: pd.DataFrame, hourly_index: pd.DatetimeIndex, sky: ClearSky) -> pd.Series:
    """Window means (`valid_utc` = window end, `window_h`, `value` W m-2) -> state at each hourly row.

    Row t inside [end - width, end) gets flux * cs(t) / mean(cs over [end - width, end]), or the flat flux
    when that window mean is at night level; rows no window covers stay NaN.
    """
    out = pd.Series(np.nan, index=hourly_index, dtype=float)
    if windows.empty:
        return out
    windows = windows.sort_values("valid_utc")
    ends = pd.DatetimeIndex(windows["valid_utc"])
    widths = windows["window_h"].to_numpy(dtype=float)
    starts = ends - pd.to_timedelta(widths, unit="h")
    if (starts[1:] < ends[:-1]).any():
        raise ValueError("overlapping radiation windows")
    position = np.searchsorted(ends.asi8, hourly_index.asi8, side="right")
    covered = position < len(ends)
    position = np.minimum(position, len(ends) - 1)
    covered &= starts.asi8[position] <= hourly_index.asi8
    if not covered.any():
        return out
    rows = hourly_index[covered]
    chosen = position[covered]
    flux = windows["value"].to_numpy(dtype=float)[chosen]
    means = sky.window_mean(ends[chosen], widths[chosen])
    shaped = (means > MINIMUM_CLEAR_SKY_IRRADIANCE) & np.isfinite(flux)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where(shaped, flux * sky.at(rows) / means, flux)
    out.loc[rows] = values
    return out


def temperature_to_hourly(samples: pd.Series, hourly_index: pd.DatetimeIndex,
                          diurnal_shape: pd.Series | None) -> pd.Series:
    """Native temperature samples -> hourly rows, as `nwp_forecast_tier.to_hourly_issue_frames`"""
    samples = samples.dropna().sort_index()
    if diurnal_shape is None:
        return samples.reindex(samples.index.union(hourly_index)).interpolate(method="time",
                                                                               limit_area="inside").reindex(hourly_index)
    inside = hourly_index[(hourly_index >= samples.index.min()) & (hourly_index <= samples.index.max())]
    return interpolate_with_diurnal_shape(samples, inside, diurnal_shape).reindex(hourly_index)


def clean_flux(values: pd.Series) -> tuple[pd.Series, int]:
    """Packing noise down to -1 W m-2 is clipped to zero as in `deaccumulate_radiation`; anything lower is NaN"""
    too_negative = values < -NEGATIVE_FLUX_TOLERANCE
    return values.mask(too_negative).clip(lower=0.0), int(too_negative.sum())


def load_product_raw(raw_root: pathlib.Path, product: str, sites: list[str], first_day: pd.Timestamp,
                     last_day: pd.Timestamp) -> pd.DataFrame:
    """Raw rows of one product, nearest grid point, the given weather-study site names, runs between the days"""
    directory = pathlib.Path(raw_root) / product
    pieces = []
    for path in sorted(directory.glob("*_*.parquet")):
        day = pd.Timestamp(path.stem.split("_")[0])
        if not (first_day <= day <= last_day):
            continue
        frame = pd.read_parquet(path, filters=[("sampling", "==", SAMPLING), ("site", "in", sites)])
        if len(frame):
            pieces.append(frame)
    if not pieces:
        raise FileNotFoundError(f"no {product} runs for {sites} between {first_day.date()} and {last_day.date()}")
    raw = pd.concat(pieces, ignore_index=True)
    for column in ("init_utc", "valid_utc", "published_utc"):
        raw[column] = pd.to_datetime(raw[column], utc=True)
    return raw


def native_steps_complete(windows: pd.DataFrame, samples: pd.Series, hours: pd.DatetimeIndex) -> bool:
    """True when the run's steps around the frame are regular: no missing step widened a window or a gap.

    ECMWF accumulates from the run start, so a missing step would silently turn two windows into one
    longer mean; the paper's tier calls such a run incomplete (`assess_runs`), and so does this check.
    """
    used = windows[(windows["valid_utc"] > hours[0])
                   & (windows["valid_utc"] - pd.to_timedelta(windows["window_h"], unit="h") <= hours[-1])]
    if used.empty or used["value"].isna().any() or used["window_h"].nunique() != 1:
        return False
    step = pd.Timedelta(hours=float(used["window_h"].iloc[0]))
    covering = samples[(samples.index >= hours[0] - step) & (samples.index <= hours[-1] + step)]
    spacing = np.diff(covering.index.asi8)
    return bool(len(covering) >= 2 and covering.index[0] <= hours[0] and covering.index[-1] >= hours[-1]
                and (spacing == step.value).all())


def product_issue_frames(raw_site: pd.DataFrame, product: str, issue_days, sky: ClearSky,
                         diurnal_shape: pd.Series | None) -> tuple[dict, pd.DataFrame]:
    """Hourly frames of one site and product per issue time, newest run public by the issue; plus a log"""
    family = FAMILIES[product]
    flux = radiation.interval_mean_flux(raw_site, family)
    flux["value"], _ = clean_flux(flux["value"])
    temperature = radiation.temperature_celsius(raw_site)
    published = raw_site.groupby("init_utc")["published_utc"]
    runs_flux = dict(tuple(flux.groupby("init_utc")))
    runs_temperature = dict(tuple(temperature.groupby("init_utc")))
    inits = np.array(sorted(runs_flux), dtype=object)

    frames, log = {}, []
    for day in issue_days:
        issue = issue_time_of_day(day)
        hours = frame_index(issue)
        candidates = [init for init in inits if init <= issue]
        status, chosen = "no_run", None
        for init in reversed(candidates):
            run_raw = raw_site[(raw_site["init_utc"] == init) & (raw_site["valid_utc"] <= hours[-1] + pd.Timedelta(hours=6))]
            if run_raw["published_utc"].max() > issue:
                continue
            chosen = init
            break
        if chosen is None:
            log.append(dict(issue_time=issue, run_time=pd.NaT, status=status))
            continue
        windows = runs_flux[chosen]
        samples = runs_temperature[chosen].set_index("valid_utc")["value"].dropna().sort_index()
        if not native_steps_complete(windows, samples, hours):
            log.append(dict(issue_time=issue, run_time=chosen, status="incomplete_run"))
            continue
        grad = window_flux_to_hourly(windows, hours, sky)
        temp = temperature_to_hourly(samples, hours, diurnal_shape)
        frame = pd.DataFrame({"temp": temp, "grad": grad}, index=hours)
        if frame.isna().any().any():
            log.append(dict(issue_time=issue, run_time=chosen, status="incomplete_run"))
            continue
        frame["run_time"] = chosen
        frame["lead_hours"] = (hours - chosen).total_seconds() / 3600
        frames[issue] = frame
        log.append(dict(issue_time=issue, run_time=chosen, status="complete"))
    return frames, pd.DataFrame(log)


def bias_corrected(frames: dict, observed_temperature: pd.Series) -> tuple[dict, pd.Series]:
    """The paper's trailing bias offset per issue; returns corrected frames and the offsets"""
    offsets = rolling_bias_by_issue(frames, observed_temperature)
    return apply_bias_correction(frames, offsets), offsets


def frames_to_long(frames: dict, arm: str, site: str) -> pd.DataFrame:
    """`{issue_time: hourly frame}` as long rows (`arm`, `site`, `issue_time`, `time`, `temp`, `grad`), restricted to
    the scored hours of each issue (`scored_hours`)."""
    if not frames:
        return pd.DataFrame(columns=["arm", "site", "issue_time", "time", "temp", "grad"])
    pieces = []
    for issue, frame in frames.items():
        start, end = scored_hours(issue)
        kept = frame[(frame.index >= start) & (frame.index < end)]
        pieces.append(pd.DataFrame({"arm": arm, "site": site, "issue_time": issue, "time": kept.index,
                                    "temp": kept["temp"].to_numpy(), "grad": kept["grad"].to_numpy()}))
    return pd.concat(pieces, ignore_index=True)


def tier_file_frames(path: pathlib.Path) -> dict:
    """{issue_time: frame} of a written benchmark tier file"""
    tier = pd.read_parquet(path)
    return {issue: group.set_index("time")[["temp", "grad"]] for issue, group in tier.groupby("issue_time")}


def inca_reference(path: pathlib.Path) -> pd.DataFrame:
    """INCA on the hourly grid without any gap fill: missing hours stay missing"""
    inca = pd.read_parquet(path, columns=["time", "temp", "grad"])
    inca["time"] = pd.to_datetime(inca["time"], utc=True)
    inca = inca.drop_duplicates("time").set_index("time").sort_index()
    return inca.reindex(pd.date_range(inca.index.min(), inca.index.max(), freq="h", name="time"))


def daylight_at(times: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Sun above the horizon at t: the rows describe the state at t"""
    import pvlib

    return pvlib.solarposition.get_solarposition(pd.DatetimeIndex(times), lat, lon)["zenith"].to_numpy() < 90.0


def common_pairs(long: pd.DataFrame, reference: pd.DataFrame, variable: str, arms: list[str]) -> pd.DataFrame:
    """Rows of every arm on the (site, issue_time, time) keys where all arms and the reference have a value"""
    observed = reference[["site", "time", variable]].rename(columns={variable: "observed"}).dropna()
    wide = long[long["arm"].isin(arms)].pivot_table(index=["site", "issue_time", "time"], columns="arm",
                                                     values=variable, aggfunc="first")
    missing_arms = [arm for arm in arms if arm not in wide.columns]
    if missing_arms:
        raise ValueError(f"arms without any value for {variable}: {missing_arms}")
    wide = wide[arms].dropna().reset_index().merge(observed, on=["site", "time"], how="inner")
    pairs = wide.melt(id_vars=["site", "issue_time", "time", "observed"], value_vars=arms, var_name="arm",
                      value_name="forecast")
    counts = pairs.groupby("arm").size()
    if counts.nunique() != 1:
        raise AssertionError(f"unequal n across arms: {counts.to_dict()}")
    return pairs


def six_hour_windows(pairs: pd.DataFrame) -> pd.DataFrame:
    """Means over (t-6h, t] for t at 00/06/12/18 UTC; only windows with all six hours in the common sample"""
    frame = pairs.copy()
    frame["window_end"] = (frame["time"] + pd.Timedelta(hours=5)).dt.floor("6h")
    grouped = frame.groupby(["arm", "site", "issue_time", "window_end"])
    out = grouped.agg(forecast=("forecast", "mean"), observed=("observed", "mean"), hours=("time", "size")).reset_index()
    out = out[out["hours"] == 6].drop(columns="hours").rename(columns={"window_end": "time"})
    return out


def add_strata(pairs: pd.DataFrame, tz: str = LOCAL_TIMEZONE) -> pd.DataFrame:
    """Adds the strata columns: `lead_day` (`D0` for hours on the local issue day, else `D+1`), `season` of the
    issue month, `model_period` (before or from `MODEL_CHANGE`) and `block` (the local issue day, the bootstrap
    unit)."""
    frame = pairs.copy()
    issue_day = frame["issue_time"].dt.tz_convert(tz).dt.normalize()
    local = frame["time"].dt.tz_convert(tz)
    offset = (local.dt.normalize() - issue_day).dt.days
    frame["lead_day"] = np.where(offset <= 0, "D0", "D+1")
    frame["season"] = issue_day.dt.month.map(SEASONS)
    frame["model_period"] = np.where(frame["issue_time"] < MODEL_CHANGE, "before_2026-05-12", "from_2026-05-12")
    frame["block"] = issue_day.dt.date
    return frame


def point_scores(pairs: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """n, bias (forecast minus observed), MAE and RMSE per group of `group_columns`."""
    error = pairs["forecast"] - pairs["observed"]
    frame = pairs.assign(error=error, absolute=error.abs(), squared=error ** 2)
    out = frame.groupby(group_columns).agg(n=("error", "size"), bias=("error", "mean"), mae=("absolute", "mean"),
                                           rmse=("squared", "mean")).reset_index()
    out["rmse"] = np.sqrt(out["rmse"])
    return out


def block_bootstrap_ratios(pairs: pd.DataFrame, reference_arm: str, resamples: int = 2000,
                           seed: int = 20261118) -> pd.DataFrame:
    """MAE and RMSE ratio of each arm to `reference_arm`, 95 % interval by resampling whole issue days"""
    frame = pairs.assign(absolute=(pairs["forecast"] - pairs["observed"]).abs(),
                         squared=(pairs["forecast"] - pairs["observed"]) ** 2)
    sums = frame.groupby(["block", "arm"])[["absolute", "squared"]].sum().unstack("arm")
    counts = frame[frame["arm"] == reference_arm].groupby("block").size().reindex(sums.index)
    rng = np.random.default_rng(seed)
    n_blocks = len(sums)
    weights = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=resamples)
    rows = []
    for arm in sums["absolute"].columns:
        absolute, squared = sums["absolute"][arm].to_numpy(), sums["squared"][arm].to_numpy()
        reference_absolute = sums["absolute"][reference_arm].to_numpy()
        reference_squared = sums["squared"][reference_arm].to_numpy()
        mae_ratio = absolute.sum() / reference_absolute.sum()
        rmse_ratio = np.sqrt(squared.sum() / reference_squared.sum())
        boot_mae = (weights @ absolute) / (weights @ reference_absolute)
        boot_rmse = np.sqrt((weights @ squared) / (weights @ reference_squared))
        rows.append(dict(arm=arm, reference_arm=reference_arm, issue_days=n_blocks, n=int(counts.sum()),
                         mae_ratio=mae_ratio, mae_ratio_low=np.quantile(boot_mae, 0.025),
                         mae_ratio_high=np.quantile(boot_mae, 0.975), rmse_ratio=rmse_ratio,
                         rmse_ratio_low=np.quantile(boot_rmse, 0.025), rmse_ratio_high=np.quantile(boot_rmse, 0.975)))
    return pd.DataFrame(rows)


def gap_fill_dependence(raw_temperature: pd.Series, issue_times, lat: float, lon: float,
                        window_days: int = 30, margin_days: int = 3) -> pd.DataFrame:
    """Per issue: largest change of the gap-filled temperature before the issue when INCA after it is unknown.

    The bias offset of an issue reads gap-filled INCA at times before the issue only. If filling the series
    truncated at the issue gives the same values in the offset window as filling the whole series, no value
    after the issue reaches the offset.
    """
    def repaired(series: pd.Series) -> pd.Series:
        frame = series.rename("temp").rename_axis("time").reset_index()
        filled, _ = repair_hourly_weather(frame, lat, lon)
        return filled.set_index("time")["temp"]

    full = repaired(raw_temperature)
    rows = []
    for issue in issue_times:
        window_start = issue - pd.Timedelta(days=window_days)
        truncated = raw_temperature[(raw_temperature.index >= window_start - pd.Timedelta(days=margin_days))
                                    & (raw_temperature.index < issue)]
        if truncated.dropna().empty:
            rows.append(dict(issue_time=issue, max_abs_difference=np.nan))
            continue
        filled = repaired(truncated)
        span = (filled.index >= window_start) & (filled.index < issue)
        truncated_fill, full_fill = filled[span], full.reindex(filled.index[span])
        same = ((truncated_fill - full_fill).abs() <= 1e-9) | (truncated_fill.isna() & full_fill.isna())
        difference = (truncated_fill - full_fill).abs()
        rows.append(dict(issue_time=issue, max_abs_difference=float(difference.max()) if difference.notna().any() else 0.0,
                         differing_hours=int((~same).sum())))
    return pd.DataFrame(rows)
