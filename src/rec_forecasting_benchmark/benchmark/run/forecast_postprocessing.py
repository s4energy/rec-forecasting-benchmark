"""Two corrections applied to the forecast-weather tier before any arm sees it.

Both are causal, and both are applied once for every arm, seed and community, like the analysis
weather gap repair (`weather_repair`).

**Diurnal shape.** The AIFS open-data feed is six-hourly and the benchmark needs hourly values. Linear
interpolation of 2 m temperature between the six-hourly samples flattens the daily cycle, so the
*anomaly* from a deterministic envelope is interpolated and the envelope added back (the radiation path
does the same with the clear-sky model as envelope). For temperature the envelope is a climatological
diurnal shape per calendar month and local hour, fitted on observations from strictly before the
evaluation window: climate information, available at issue time.

**Bias.** Raw NWP carries a site-dependent offset, chiefly from the difference between the elevation
of the model grid cell and that of the site. The minimal form of Model Output Statistics removes a
constant per site and issue, estimated on a trailing window of forecast-observation pairs that were
both available before the issue time. No pre-window forecast archive is needed and no future
information can enter.

Both corrections are switchable; the uncorrected tier is the one of the paper's forecast-weather
experiments.
"""

import logging

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.utils.time_windows import as_utc

LOGGER = logging.getLogger("benchmark.run.forecast_postprocessing")

DEFAULT_BIAS_WINDOW_DAYS = 30
# Ten elapsed runs at about fifty usable pairs each. An offset from fewer than ten days of weather
# is noise, not a site bias.
MINIMUM_BIAS_PAIRS = 500
DIURNAL_KEYS = ("month", "hour")


def fit_diurnal_shape(observed: pd.Series, end: str | pd.Timestamp, tz: str = "Europe/Vienna") -> pd.Series:
    """Climatological deviation from the daily mean, per calendar month and local hour.

    `observed` is an hourly UTC-indexed observation series, `end` the first timestamp that may not
    be used - the start of the evaluation window. The shape is a climatology, so it carries no
    information about any particular day.
    """
    observed = observed[observed.index < as_utc(end)].dropna()
    if observed.empty:
        raise ValueError(f"no observations before {end} to fit a diurnal shape on")
    local = observed.copy()
    local.index = local.index.tz_convert(tz)
    frame = pd.DataFrame({"value": local.to_numpy()}, index=local.index)
    frame["day"] = frame.index.date
    frame["month"] = frame.index.month
    frame["hour"] = frame.index.hour
    # only whole days, so the daily mean is not itself a function of which hours are present
    complete = frame.groupby("day").value.transform("size") == 24
    frame = frame[complete]
    if frame.empty:
        raise ValueError(f"no complete local day before {end} to fit a diurnal shape on")
    frame["anomaly"] = frame.value - frame.groupby("day").value.transform("mean")
    shape = frame.groupby(list(DIURNAL_KEYS)).anomaly.mean()
    LOGGER.info("diurnal shape fitted on %d complete days before %s, amplitude %.2f to %.2f K",
                frame.day.nunique(), end, shape.min(), shape.max())
    return shape.rename("anomaly")


def interpolate_with_diurnal_shape(samples: pd.Series, hourly_index: pd.DatetimeIndex,
                                   shape: pd.Series, tz: str = "Europe/Vienna") -> pd.Series:
    """Hourly temperature from six-hourly samples, interpolating the anomaly from `shape`.

    The envelope carries the daily cycle, the run carries the level and the synoptic evolution.
    At the sample times the result is the sample: the envelope is subtracted and added back.
    """
    combined = samples.index.union(hourly_index)
    envelope = diurnal_envelope(combined, shape, tz)
    anomaly = (samples - envelope.reindex(samples.index)).reindex(combined).interpolate(method="time")
    return (anomaly + envelope).reindex(hourly_index)


def diurnal_envelope(index: pd.DatetimeIndex, shape: pd.Series, tz: str = "Europe/Vienna") -> pd.Series:
    """The diurnal shape looked up at each timestamp's local month and hour; KeyError for a missing entry."""
    # the shape is keyed by local (Europe/Vienna) month and hour, so DST shifts the envelope with the clock
    local = index.tz_convert(tz)
    keys = pd.MultiIndex.from_arrays([local.month, local.hour], names=list(DIURNAL_KEYS))
    values = shape.reindex(keys).to_numpy()
    if np.isnan(values).any():
        missing = sorted(set(keys[np.isnan(values)]))
        raise KeyError(f"the diurnal shape has no entry for {missing[:5]}")
    return pd.Series(values, index=index)


def rolling_bias_by_issue(frames: dict, observed: pd.Series, column: str = "temp",
                          window_days: int = DEFAULT_BIAS_WINDOW_DAYS,
                          minimum_pairs: int = MINIMUM_BIAS_PAIRS) -> pd.Series:
    """Additive offset per issue time: mean(forecast - observed) over the trailing window.

    A run contributes only once its **whole** horizon has been observed (two to three days after its
    issue), so the pairs cover every hour of the day and every lead, not only the few night hours that
    have elapsed at the run's own issue time.

    Strictly causal: a frame enters the history only when every hour of it, and the matching
    observation, lies before the issue being corrected. Issues with fewer than `minimum_pairs` usable
    pairs get an offset of 0.0 and are counted in the log.

    Args:
        frames: forecast frames `{issue_time (UTC): frame indexed by UTC valid time}`.
        observed: hourly observed series (analysis weather), UTC-indexed.
        column: weather column to correct.
        window_days: length of the trailing window of valid times before the issue, in days.
        minimum_pairs: fewest pairs for a non-zero offset.

    Returns:
        The offset (forecast minus observed, in the column's unit) per issue time, named `<column>_bias`.
    """
    observed = observed.dropna()
    window = pd.Timedelta(days=window_days)
    issues = sorted(frames)
    # each run, with the moment its last horizon hour becomes observable
    elapsed_at = [(max(frames[issue].index), issue) for issue in issues]
    elapsed_at.sort()

    # Every (run, lead) pair is a record of its own. Consecutive runs overlap by 26 h, and
    # keeping one value per valid time would retain the freshest - that is, the shortest lead -
    # for every hour, so the offset would be estimated on a lead distribution the correction is
    # never applied to.
    valid_times = np.empty(0, dtype="datetime64[ns]")
    differences = np.empty(0, dtype=float)
    offsets, thin, next_run = {}, 0, 0
    for issue_time in issues:
        while next_run < len(elapsed_at) and elapsed_at[next_run][0] < issue_time:
            frame = frames[elapsed_at[next_run][1]]
            matched = observed.reindex(frame.index).dropna()
            if len(matched):
                valid_times = np.concatenate([valid_times, matched.index.tz_convert(None).to_numpy()])
                differences = np.concatenate(
                    [differences, frame.loc[matched.index, column].to_numpy() - matched.to_numpy()])
            next_run += 1
        keep = valid_times >= np.datetime64((issue_time - 2 * window).tz_convert(None))
        valid_times, differences = valid_times[keep], differences[keep]
        inside = ((valid_times < np.datetime64(issue_time.tz_convert(None)))
                  & (valid_times >= np.datetime64((issue_time - window).tz_convert(None))))
        recent = pd.Series(differences[inside])
        if len(recent) < minimum_pairs:
            offsets[issue_time] = 0.0
            thin += 1
        else:
            offsets[issue_time] = float(recent.mean())

    series = pd.Series(offsets, name=f"{column}_bias").sort_index()
    LOGGER.info("bias by issue over %d issues: median %.2f, range %.2f to %.2f, %d issues below "
                "%d pairs left uncorrected", len(series), series.median(), series.min(), series.max(),
                thin, minimum_pairs)
    return series


def apply_bias_correction(frames: dict, offsets: pd.Series, column: str = "temp") -> dict:
    """Subtract each issue's offset from its own frame; the frames are not modified in place"""
    corrected = {}
    for issue_time, frame in frames.items():
        offset = float(offsets.get(issue_time, 0.0))
        frame = frame.copy()
        frame[column] = frame[column] - offset
        frame[f"{column}_bias_correction"] = offset
        corrected[issue_time] = frame
    return corrected
