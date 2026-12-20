"""Turns the archived AIFS point series into the forecast weather tier of the benchmark.

The benchmark issues a 72 h horizon at 03:00 local (Europe/Vienna) on the issue day D. The horizon starts at
local midnight of D-1; its first 24 h are the past and use the INCA analysis, hours 24-71 are the
future and, in the forecast tier, use the 12z ECMWF AIFS run of D-1, which was public at issue time
(ECMWF publishes the AIFS about six hours after the run; 12 UTC + 6 h is well before 03:00 local D).
It is not necessarily the newest public run: the 18z run of D-1 can also be public at issue time
(`run_cycle_hour_utc=18` builds that tier). The benchmark horizon is 72 absolute hours from its origin, local midnight D-1,
so horizon hour 24 is origin + 24 h: 22:00 UTC D-1 when the origin lies in summer time, 23:00 UTC
D-1 in winter time, that is lead 10 or 11 of the run. The frame always starts at lead 10 and ends
at lead 59, the last hour before the run's 60 h range ends, which covers origin + 72 h in every
case including the two DST transition days:

    run_time     12:00 UTC D-1
    issue_time   03:00 local D  = 01:00 UTC D (CEST) / 02:00 UTC D (CET)        key of the output
    first hour   22:00 UTC D-1                                                  lead 10 h
    last hour    23:00 UTC D+1                                                  lead 59 h

    origin (local midnight D-1)           horizon hour 24      horizon hour 71 (last)   leads needed
    summer time                           22:00 UTC D-1        21:00 UTC D+1            10-57
    winter time                           23:00 UTC D-1        22:00 UTC D+1            11-58
    2025-03-29 (CET->CEST on day D)       23:00 UTC D-1        22:00 UTC D+1            11-58
    2025-10-25 (CEST->CET on day D)       22:00 UTC D-1        21:00 UTC D+1            10-57

The consumer masks the frame with its own horizon timestamps; the extra rows at either end are
never used. Only the issue key depends on the local clock: 03:00 of the issue day is localised in
Europe/Vienna and converted to UTC. 03:00 exists unambiguously on both transition days (spring
02:00 -> 03:00, autumn 03:00 -> 02:00), so no fold or gap rule is needed. Lead 6 is required as the
left bracket for the interpolation to lead 10, so the coverage check demands steps 6-60 of both
channels and the radiation is de-accumulated across 6 -> 12 like every later step.

Units and conventions of the output follow the INCA reference frames: `temp` in degree Celsius,
`grad` in W m^-2, the hourly row at time t describing the state at t (the INCA radiation convention,
checked by `determine_inca_gl_convention.py`).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run.forecast_postprocessing import interpolate_with_diurnal_shape
from rec_forecasting_benchmark.weather_study.nwp_cycle_comparison import weather_study_run_to_long

from rec_forecasting_benchmark.data_preprocessing.clear_sky import (
    MINIMUM_CLEAR_SKY_IRRADIANCE,
    get_clear_sky_irradiance,
)

PRODUCT = "aifs"
RUN_CYCLE_HOUR_UTC = 12
SUPPORTED_RUN_CYCLES_UTC = (12, 18)
ARCHIVE_FORMATS = ("benchmark", "weather_study")
STEP_HOURS = 6
STEP_SECONDS = STEP_HOURS * 3600
# 22:00 UTC of D-1 in summer time; the frame starts there in both seasons (see the module docstring)
FRAME_START_HOUR_UTC = 22
FRAME_ROWS = 50
RADIATION_CHANNEL = "grad"
TEMPERATURE_CHANNEL = "temp"
ACCUMULATED_RADIATION_UNITS = "J m**-2"
FLUX_UNITS = "W m**-2"
RADIATION_NEGATIVE_TOLERANCE_W_M2 = 1.0
LOCAL_TIMEZONE = "Europe/Vienna"
ISSUE_HOUR_LOCAL = 3
CLEAR_SKY_SAMPLING = "10min"
OUTPUT_COLUMNS = ["time", "issue_time", "run_time", "lead_hours", "temp", "grad"]
COVERAGE_STATUSES = ("complete", "incomplete", "absent_in_archive", "not_fetched", "not_public_at_issue")
DEFAULT_TIER_NAME = "aifs"
WEATHER_STUDY_SAMPLING = "nearest"
CELSIUS_UNITS = "degree_Celsius"


def check_run_cycle(run_cycle_hour_utc: int) -> int:
    """Returns the run cycle hour (UTC) unchanged; raises ValueError unless it is in SUPPORTED_RUN_CYCLES_UTC."""
    if run_cycle_hour_utc not in SUPPORTED_RUN_CYCLES_UTC:
        raise ValueError(f"run cycle {run_cycle_hour_utc} UTC not in {SUPPORTED_RUN_CYCLES_UTC}")
    return run_cycle_hour_utc


def first_lead_hours(run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC) -> int:
    """Lead in hours after the run of the first frame row (22:00 UTC of D-1): 12z -> 10, 18z -> 4"""
    return FRAME_START_HOUR_UTC - check_run_cycle(run_cycle_hour_utc)


def last_lead_hours(run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC) -> int:
    """Lead at which the frame ends, exclusive (the frame has FRAME_ROWS hourly rows): 12z -> 60, 18z -> 54"""
    return first_lead_hours(run_cycle_hour_utc) + FRAME_ROWS


def required_steps(run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC) -> tuple[int, ...]:
    """6-hourly steps (hours after the run) both channels must carry for the frame to be built.

    From the step at or before the first frame lead (the left interpolation bracket) to the step at
    or after the last frame lead. 12z -> 6..60; 18z -> 0..54, where step 0 brackets lead 4.
    """
    first = first_lead_hours(run_cycle_hour_utc) // STEP_HOURS * STEP_HOURS
    last = -(-(last_lead_hours(run_cycle_hour_utc) - 1) // STEP_HOURS) * STEP_HOURS
    return tuple(range(first, last + 1, STEP_HOURS))


FIRST_LEAD_HOURS = first_lead_hours()
LAST_LEAD_HOURS = last_lead_hours()
REQUIRED_STEPS = required_steps()


def resolve_archive_dir(raw_dir: str | Path) -> Path:
    """Accepts the archive root (resolved to its `aifs/` folder, the benchmark archive) or a product folder.

    The weather-study archive (`raw/aifs_single/`) must be passed as the product folder.
    """
    raw_dir = Path(raw_dir)
    if not any(raw_dir.glob("*.parquet")) and (raw_dir / PRODUCT).is_dir():
        return raw_dir / PRODUCT
    return raw_dir


def load_raw_archive(raw_dir: str | Path, run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC,
                     archive_format: str = "benchmark") -> pd.DataFrame:
    """Concatenates every daily file of the archive, all sites, one run cycle only.

    Returns the long layout (product, run_time UTC, valid_time UTC, step_hours, site 'lat,lon', channel
    temp [degC] / grad [J m-2 accumulated], value, units), one row per site, run, step and channel.
    `archive_format` "benchmark" reads `<run day>.parquet` files of `download_nwp_provider_archives.py`;
    "weather_study" reads `<YYYYMMDD>_<cycle>.parquet` files of the weather-study archive, keeps the
    nearest-grid-point rows (like the benchmark archive) and adds `published_utc` (UTC).
    """
    check_run_cycle(run_cycle_hour_utc)
    if archive_format not in ARCHIVE_FORMATS:
        raise ValueError(f"archive format {archive_format} not in {ARCHIVE_FORMATS}")
    archive_dir = resolve_archive_dir(raw_dir)
    pattern = "*.parquet" if archive_format == "benchmark" else f"*_{run_cycle_hour_utc:02d}.parquet"
    paths = sorted(archive_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no daily parquet files {pattern} in {archive_dir}")
    if archive_format == "benchmark":
        frame = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    else:
        frame = pd.concat(
            [weather_study_run_to_long(pd.read_parquet(path), WEATHER_STUDY_SAMPLING, keep_provenance=True)
             for path in paths],
            ignore_index=True,
        ).assign(product=PRODUCT)
        frame["published_utc"] = pd.to_datetime(frame["published_utc"], utc=True)
    frame["run_time"] = pd.to_datetime(frame["run_time"], utc=True)
    frame["valid_time"] = pd.to_datetime(frame["valid_time"], utc=True)
    frame = frame[
        (frame["product"] == PRODUCT) & (frame["run_time"].dt.hour == run_cycle_hour_utc)
    ]
    return frame.sort_values(["site", "run_time", "channel", "step_hours"]).reset_index(drop=True)


def list_absent_run_days(raw_dir: str | Path) -> list[pd.Timestamp]:
    """Run days the download marked as missing from the ECMWF archive (HTTP 404)"""
    archive_dir = resolve_archive_dir(raw_dir)
    return sorted(
        pd.Timestamp(path.stem).tz_localize("UTC") for path in archive_dir.glob("*.absent")
    )


def select_site(archive: pd.DataFrame, site: str,
                run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC) -> pd.DataFrame:
    """One site out of the archive frame, with the one-run-per-day invariant checked"""
    frame = archive[archive["site"] == site].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"site {site} not in archive")
    runs_per_day = frame.groupby(frame["run_time"].dt.floor("D"))["run_time"].nunique()
    if (runs_per_day != 1).any():
        offending = runs_per_day[runs_per_day != 1].index.date.tolist()
        raise ValueError(f"site {site}: more than one cycle-{run_cycle_hour_utc} run on {offending}")
    duplicates = frame.duplicated(["run_time", "step_hours", "channel"])
    if duplicates.any():
        raise ValueError(f"site {site}: duplicate (run_time, step_hours, channel) rows")
    return frame


def load_raw_aifs(raw_dir: str | Path, site: str, run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC,
                  archive_format: str = "benchmark") -> pd.DataFrame:
    """Daily archive files concatenated for one site, one run cycle, one run per day"""
    return select_site(load_raw_archive(raw_dir, run_cycle_hour_utc, archive_format), site, run_cycle_hour_utc)


def deaccumulate_radiation(frame: pd.DataFrame, require_step_zero: bool = False) -> pd.DataFrame:
    """Replaces the accumulated radiation rows by the mean flux over each 6 h step.

    ECMWF publishes surface solar radiation downwards as J m^-2 accumulated since the start of the
    run, so the value at step s is the integral over [run_time, run_time + s h]. The mean flux over
    the step ending at s is (acc[s] - acc[s - 6]) / 21600 s; the first step of the run starts from
    an accumulation of zero, which is also what the archive stores at step 0. The flux row keeps
    the valid_time of the step end, its `step_range` names the window ("6-12"), `step_type` is
    "avg" and the units are W m^-2.

    A flux is only formed when the previous step is present: a gap of 12 h would otherwise be
    averaged into one 6 h number and the missing step would vanish. Such rows carry NaN and are
    reported as incomplete downstream. The step 0 row has a zero length window and is dropped.

    GRIB packs the accumulations as float32, so consecutive values can differ by a few hundred
    J m^-2 in the wrong direction (about 0.1 W m^-2); those are clipped to zero. Anything below
    -RADIATION_NEGATIVE_TOLERANCE_W_M2 is a data error and raises.

    With `require_step_zero` (cycles whose required steps start at 0) the step 0 row must be present:
    without it the step 6 flux is NaN, so a missing lead 0 shows up downstream as a missing step.
    """
    radiation = frame[frame["channel"] == RADIATION_CHANNEL].copy()
    others = frame[frame["channel"] != RADIATION_CHANNEL]
    wrong_units = set(radiation["units"].unique()) - {ACCUMULATED_RADIATION_UNITS}
    if wrong_units:
        raise ValueError(f"radiation units {wrong_units}, expected {ACCUMULATED_RADIATION_UNITS}")

    radiation = radiation.sort_values(["site", "run_time", "step_hours"])
    grouped = radiation.groupby(["site", "run_time"], sort=False)
    previous_step = grouped["step_hours"].shift()
    previous_accumulation = grouped["value"].shift()
    # only the very first step of a run may lack a predecessor row, because the accumulation is
    # zero at step 0 by definition; any later first present step means an earlier step is missing
    is_first = previous_step.isna()
    previous_accumulation = previous_accumulation.where(~is_first, 0.0)
    contiguous = (previous_step == radiation["step_hours"] - STEP_HOURS).where(
        ~is_first, (radiation["step_hours"] == 0) if require_step_zero else (radiation["step_hours"] <= STEP_HOURS)
    )

    flux = (radiation["value"] - previous_accumulation) / STEP_SECONDS
    flux = flux.where(contiguous, np.nan)
    too_negative = flux < -RADIATION_NEGATIVE_TOLERANCE_W_M2
    if too_negative.any():
        worst = radiation.loc[too_negative.idxmax()]
        raise ValueError(
            f"accumulated radiation decreases by {flux.min():.2f} W m^-2 at site {worst['site']} "
            f"run {worst['run_time']} step {worst['step_hours']}"
        )
    radiation["value"] = flux.clip(lower=0.0)
    radiation["units"] = FLUX_UNITS
    radiation["step_type"] = "avg"
    radiation["step_range"] = [
        f"{step - STEP_HOURS}-{step}" for step in radiation["step_hours"]
    ]
    radiation = radiation[radiation["step_hours"] > 0]

    return (
        pd.concat([others, radiation], ignore_index=True)
        .sort_values(["site", "run_time", "channel", "step_hours"])
        .reset_index(drop=True)
    )


def issue_time_for_run(run_time: pd.Timestamp, issue_time_local_hour: int, tz: str) -> pd.Timestamp:
    """03:00 local on the day after the run day, as a UTC timestamp"""
    issue_day = (run_time.tz_convert("UTC") + pd.Timedelta(days=1)).date()
    local = pd.Timestamp(issue_day) + pd.Timedelta(hours=issue_time_local_hour)
    # 03:00 local exists exactly once on both DST transition days, so plain localisation is unambiguous
    return local.tz_localize(tz).tz_convert("UTC")


def latest_required_publication(frame: pd.DataFrame,
                                run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC) -> pd.Series | None:
    """Latest `published_utc` (UTC) over the required steps of both channels, per (site, run_time).

    `frame` is the raw archive (before de-accumulation, so the radiation step 0 row counts). Returns
    None when the archive carries no publication times (the benchmark archive), in which case
    availability is not checked.
    """
    if "published_utc" not in frame.columns:
        return None
    required = frame[frame["step_hours"].isin(required_steps(run_cycle_hour_utc))]
    return required.groupby(["site", "run_time"])["published_utc"].max()


def assess_runs(flux_frame: pd.DataFrame, issue_time_local_hour: int = ISSUE_HOUR_LOCAL,
                tz: str = LOCAL_TIMEZONE, run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC,
                latest_publication: pd.Series | None = None) -> pd.DataFrame:
    """One row per run: whether every required step of both channels carries a value, and is public.

    Expects the output of `deaccumulate_radiation`; a radiation step whose predecessor was
    missing is NaN there and counts as missing here, so a gap never gets interpolated over.
    `latest_publication` (see `latest_required_publication`) enables the availability rule: a run
    with a required step published after its issue time (03:00 local on the issue day) has
    `public_at_issue` False and is not `complete`. Without it `public_at_issue` is True everywhere.
    """
    steps_required = required_steps(run_cycle_hour_utc)
    records = []
    for (site, run_time), run in flux_frame.groupby(["site", "run_time"]):
        missing = []
        for channel in (TEMPERATURE_CHANNEL, RADIATION_CHANNEL):
            present = set(run[(run["channel"] == channel) & run["value"].notna()]["step_hours"])
            missing.extend(
                f"{channel}:{step}" for step in steps_required
                if step not in present and not (channel == RADIATION_CHANNEL and step == 0)
            )
        issue_time = issue_time_for_run(run_time, issue_time_local_hour, tz)
        public = True
        if latest_publication is not None:
            published = latest_publication.get((site, run_time), pd.NaT)
            public = bool(pd.notna(published) and published <= issue_time)
        records.append({
            "site": site,
            "run_time": run_time,
            "issue_time": issue_time,
            "complete": not missing and public,
            "missing_steps": ",".join(missing),
            "public_at_issue": public,
        })
    columns = ["site", "run_time", "issue_time", "complete", "missing_steps", "public_at_issue"]
    return pd.DataFrame.from_records(records, columns=columns)


def step_window_clear_sky_mean(step_ends: pd.DatetimeIndex, lat_lon: str) -> pd.Series:
    """Clear sky irradiance averaged at 10 min over the true window [end - 6 h, end] of each step"""
    fine_index = pd.date_range(
        step_ends.min() - pd.Timedelta(hours=STEP_HOURS), step_ends.max(),
        freq=CLEAR_SKY_SAMPLING, tz="UTC",
    )
    fine = get_clear_sky_irradiance(fine_index, lat_lon)
    return pd.Series(
        [fine[(fine.index >= end - pd.Timedelta(hours=STEP_HOURS)) & (fine.index <= end)].mean()
         for end in step_ends],
        index=step_ends,
    )


def distribute_step_flux(step_flux: pd.Series, hourly_index: pd.DatetimeIndex,
                         lat_lon: str) -> pd.Series:
    """Scales the clear sky diurnal shape to each 6 h mean flux.

    `step_flux` is indexed by the valid_time at the END of each step and describes the energy
    accumulated over [step_end - 6 h, step_end]. The hourly value at a row time t inside that
    window is flux * cs(t) / mean(cs over the window), with cs the instantaneous clear sky
    irradiance and the window mean taken at 10 min resolution over exactly the accumulation
    window. So the hourly rows follow the diurnal shape, and the mean is preserved for the
    underlying 10 min distribution the rows sample - not for the six hourly samples themselves,
    whose plain average is off by the curvature of the clear sky curve within the step. Weighting
    the rows by anything but the same window they are normalised with shifts energy between the
    morning and the afternoon steps. Steps whose window mean clear sky irradiance is below the night
    threshold get the flat step flux instead, which is zero or a numerical residue.
    """
    window_mean = step_window_clear_sky_mean(step_flux.index, lat_lon)
    full_index = pd.date_range(
        step_flux.index.min() - pd.Timedelta(hours=STEP_HOURS), step_flux.index.max(),
        freq="1h", inclusive="left", tz="UTC",
    )
    instantaneous = get_clear_sky_irradiance(full_index, lat_lon)
    hourly = pd.Series(np.nan, index=full_index, dtype=float)
    for step_end, flux in step_flux.items():
        rows = full_index[(full_index >= step_end - pd.Timedelta(hours=STEP_HOURS))
                          & (full_index < step_end)]
        if window_mean[step_end] > MINIMUM_CLEAR_SKY_IRRADIANCE and pd.notna(flux):
            hourly.loc[rows] = flux * instantaneous.loc[rows] / window_mean[step_end]
        else:
            hourly.loc[rows] = flux
    return hourly.reindex(hourly_index)


def to_hourly_issue_frames(frame: pd.DataFrame, issue_time_local_hour: int = ISSUE_HOUR_LOCAL,
                           tz: str = LOCAL_TIMEZONE,
                           diurnal_shape: pd.Series | None = None,
                           run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC) -> dict[pd.Timestamp, pd.DataFrame]:
    """Hourly INCA-like weather for every complete run of one site, keyed by issue time.

    `frame` is the raw archive of a single site (see `load_raw_aifs`); the radiation is
    de-accumulated here. Each value frame is indexed by the UTC timestamp `time` from lead
    `first_lead_hours(cycle)` up to, excluding, `last_lead_hours(cycle)` (12z: 10..59, 18z: 4..53, 50 rows;
    see the module docstring for why that covers the benchmark horizon on every day), and carries the
    columns `temp` (degree Celsius, see below), `grad` (W m^-2, see `distribute_step_flux`), `run_time`
    and `lead_hours`.

    Temperature follows the same principle as radiation: interpolate the anomaly from a
    deterministic envelope, then add the envelope back. With `diurnal_shape` (a climatological
    deviation from the daily mean per month and local hour, fitted on pre-window observations by
    `forecast_postprocessing.fit_diurnal_shape`) the daily cycle survives the six-hourly sampling.
    Without it the interpolation is linear, which flattens the cycle well below the observed
    daily range - that is the uncorrected AIFS tier of the paper's forecast-weather experiments,
    not the main tier. Runs with any missing required step are left out and
    show up in `assess_runs`.
    """
    sites = frame["site"].unique()
    if len(sites) != 1:
        raise ValueError(f"expected the archive of one site, got {list(sites)}")
    lat_lon = str(sites[0])

    steps_required = required_steps(run_cycle_hour_utc)
    flux_frame = deaccumulate_radiation(frame, require_step_zero=steps_required[0] == 0)
    assessment = assess_runs(flux_frame, issue_time_local_hour, tz, run_cycle_hour_utc,
                             latest_required_publication(frame, run_cycle_hour_utc)).set_index("run_time")
    frames = {}
    for run_time, run in flux_frame.groupby("run_time"):
        if not assessment.loc[run_time, "complete"]:
            continue
        issue_time = assessment.loc[run_time, "issue_time"]
        horizon_start = run_time + pd.Timedelta(hours=first_lead_hours(run_cycle_hour_utc))
        horizon_end = run_time + pd.Timedelta(hours=last_lead_hours(run_cycle_hour_utc))
        hourly_index = pd.date_range(horizon_start, horizon_end, freq="1h", inclusive="left",
                                     tz="UTC", name="time")

        temperature = run[run["channel"] == TEMPERATURE_CHANNEL].set_index("valid_time")["value"]
        if diurnal_shape is None:
            temperature = (
                temperature.reindex(temperature.index.union(hourly_index))
                .interpolate(method="time")
                .reindex(hourly_index)
            )
        else:
            temperature = interpolate_with_diurnal_shape(temperature, hourly_index, diurnal_shape, tz)
        radiation_steps = run[run["channel"] == RADIATION_CHANNEL].set_index("valid_time")["value"]
        radiation = distribute_step_flux(radiation_steps, hourly_index, lat_lon)

        hourly = pd.DataFrame({"temp": temperature, "grad": radiation}, index=hourly_index)
        if hourly.isna().any().any():
            raise ValueError(f"run {run_time}: hourly frame has gaps after interpolation")
        hourly["run_time"] = run_time
        hourly["lead_hours"] = (hourly.index - run_time).total_seconds() / 3600
        frames[issue_time] = hourly
    return frames


def build_coverage(assessment: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp,
                   absent_run_days: list[pd.Timestamp] | None = None,
                   issue_time_local_hour: int = ISSUE_HOUR_LOCAL,
                   tz: str = LOCAL_TIMEZONE,
                   run_cycle_hour_utc: int = RUN_CYCLE_HOUR_UTC) -> pd.DataFrame:
    """One row per issue day in [start, end) with the state of the run that serves it.

    Status `not_public_at_issue`: the run is complete but a required step was published after the
    issue time (only for archives with publication times, see `assess_runs`).
    """
    issue_days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D", inclusive="left")
    absent = {day.tz_convert("UTC").normalize() for day in (absent_run_days or [])}
    by_run_day = assessment.set_index(assessment["run_time"].dt.normalize())
    records = []
    for issue_day in issue_days:
        run_day = (issue_day - pd.Timedelta(days=1)).tz_localize("UTC")
        run_time = run_day + pd.Timedelta(hours=run_cycle_hour_utc)
        if run_day in by_run_day.index:
            row = by_run_day.loc[run_day]
            missing = row["missing_steps"]
            if row["complete"]:
                status = "complete"
            elif not missing and not row["public_at_issue"]:
                status = "not_public_at_issue"
            else:
                status = "incomplete"
        elif run_day in absent:
            status, missing = "absent_in_archive", ""
        else:
            status, missing = "not_fetched", ""
        records.append({
            "issue_day": issue_day.date(),
            "issue_time": issue_time_for_run(run_time, issue_time_local_hour, tz),
            "run_time": run_time,
            "status": status,
            "missing_steps": missing,
        })
    return pd.DataFrame.from_records(
        records, columns=["issue_day", "issue_time", "run_time", "status", "missing_steps"]
    )


def site_file_stem(site: str) -> str:
    """File name part of a site key: 'lat,lon' becomes 'lat_lon'."""
    return site.replace(",", "_")


def write_forecast_tier(site: str, frames: dict[pd.Timestamp, pd.DataFrame], out_dir: str | Path,
                        coverage: pd.DataFrame, tier_name: str = DEFAULT_TIER_NAME) -> tuple[Path, Path]:
    """Writes `<tier_name>_tier_<lat>_<lon>.parquet` and the coverage csv for one site.

    The coverage csv is `coverage_<lat>_<lon>.csv` for the default tier `aifs` and
    `coverage_<tier_name>_<lat>_<lon>.csv` for any other tier, so tiers share a directory safely.

    The parquet has one row per (issue_time, time), both UTC, with `run_time`, `lead_hours`,
    `temp` and `grad`; it is the layout `benchmark.run.data_loading.load_forecast_tier` reads. The csv is
    the frame of `build_coverage`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = site_file_stem(site)
    parquet_path = out_dir / f"{tier_name}_tier_{stem}.parquet"
    coverage_prefix = "coverage" if tier_name == DEFAULT_TIER_NAME else f"coverage_{tier_name}"
    coverage_path = out_dir / f"{coverage_prefix}_{stem}.csv"

    if frames:
        table = pd.concat(
            [hourly.reset_index().assign(issue_time=issue) for issue, hourly in frames.items()],
            ignore_index=True,
        )[OUTPUT_COLUMNS].sort_values(["issue_time", "time"]).reset_index(drop=True)
    else:
        table = pd.DataFrame(columns=OUTPUT_COLUMNS)
    table.to_parquet(parquet_path, index=False)
    coverage.to_csv(coverage_path, index=False)
    return parquet_path, coverage_path
