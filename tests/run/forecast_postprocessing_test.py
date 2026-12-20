"""The two corrections applied to the forecast-weather tier: diurnal shape and rolling bias."""
import numpy as np
import pandas as pd
import pytest

from rec_forecasting_benchmark.benchmark.run import forecast_postprocessing as post

TZ = "Europe/Vienna"
EVALUATION_START = "2025-03-01"


def synthetic_observations(amplitude=6.0, start="2024-01-01", days=425):
    index = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    local_hour = index.tz_convert(TZ).hour.to_numpy()
    daily_mean = 10.0 + 5.0 * np.sin(np.arange(len(index)) / (24 * 30))
    cycle = -amplitude / 2 * np.cos(2 * np.pi * (local_hour - 3) / 24)
    return pd.Series(daily_mean + cycle, index=index, name="temp")


def test_diurnal_shape_recovers_the_planted_cycle():
    observed = synthetic_observations(amplitude=6.0)
    shape = post.fit_diurnal_shape(observed, EVALUATION_START)
    assert shape.index.names == list(post.DIURNAL_KEYS)
    assert shape.max() - shape.min() == pytest.approx(6.0, abs=0.2)
    assert shape.groupby("month").mean().abs().max() < 1e-9, "an anomaly from the daily mean sums to zero"


def test_diurnal_shape_never_reads_the_evaluation_window():
    observed = synthetic_observations(days=500)
    observed[observed.index >= pd.Timestamp(EVALUATION_START, tz="UTC")] = 999.0
    shape = post.fit_diurnal_shape(observed, EVALUATION_START)
    assert shape.abs().max() < 10.0, "the poisoned hours after the cutoff must not enter"


def test_shape_interpolation_keeps_the_samples_and_restores_the_amplitude():
    observed = synthetic_observations(amplitude=8.0)
    shape = post.fit_diurnal_shape(observed, EVALUATION_START)
    truth = synthetic_observations(amplitude=8.0, start="2025-03-02", days=3)
    samples = truth.iloc[::6]                         # the six-hourly AIFS sampling
    hourly_index = truth.index

    shaped = post.interpolate_with_diurnal_shape(samples, hourly_index, shape)
    linear = samples.reindex(samples.index.union(hourly_index)).interpolate(method="time").reindex(hourly_index)

    assert shaped.reindex(samples.index).to_numpy() == pytest.approx(samples.to_numpy(), abs=1e-9), \
        "at a sample time the envelope is subtracted and added back"

    def daily_range(series):
        return float(series.groupby(series.index.tz_convert(TZ).date).agg(lambda x: x.max() - x.min()).mean())

    assert daily_range(linear) < 0.90 * daily_range(truth), "linear interpolation flattens the cycle"
    assert daily_range(shaped) == pytest.approx(daily_range(truth), rel=0.05)
    assert np.abs(shaped - truth).mean() < np.abs(linear - truth).mean()


def test_diurnal_envelope_refuses_a_month_it_was_not_fitted_on():
    shape = post.fit_diurnal_shape(synthetic_observations(start="2024-06-01", days=40), EVALUATION_START)
    assert set(shape.index.get_level_values("month")) == {6, 7}
    index = pd.date_range("2025-03-02", periods=24, freq="h", tz="UTC")
    with pytest.raises(KeyError, match="no entry"):
        post.diurnal_envelope(index, shape)


def issue_frames(bias=1.5, issues=60, first="2025-03-01", bias_by_lead=None):
    """Issue frames as in the forecast tier: the 12 UTC run of D-1 serves an issue at 02:00 UTC of D0 and its
    frame holds leads 10..59, so only three hours of it have elapsed at its own issue time."""
    frames = {}
    for day in range(issues):
        run_time = pd.Timestamp(first, tz="UTC") + pd.Timedelta(days=day - 1, hours=12)
        issue_time = (run_time + pd.Timedelta(hours=14)).floor("h")
        leads = np.arange(10, 60)
        index = pd.DatetimeIndex([run_time + pd.Timedelta(hours=int(lead)) for lead in leads], name="time")
        offset = bias if bias_by_lead is None else np.array([bias_by_lead(int(lead)) for lead in leads])
        frames[issue_time] = pd.DataFrame({"temp": 10.0 + offset, "grad": 0.0}, index=index)
    return frames


def test_the_offset_uses_every_lead_not_only_the_hours_elapsed_at_issue_time():
    """A frame holds leads 10..59 and the issue falls 14 h after the run, so three hours of it are
    in the past at its own issue. Estimating on those alone gives a nocturnal correction applied to
    all fifty leads."""
    # a bias that grows with lead time: 0.0 at lead 10, 4.9 at lead 59
    frames = issue_frames(issues=60, bias_by_lead=lambda lead: 0.1 * (lead - 10))
    index = pd.date_range("2025-02-20", periods=24 * 90, freq="h", tz="UTC")
    observed = pd.Series(10.0, index=index)
    offsets = post.rolling_bias_by_issue(frames, observed, minimum_pairs=100)

    mean_over_all_leads = float(np.mean([0.1 * (lead - 10) for lead in range(10, 60)]))
    assert offsets.iloc[-1] == pytest.approx(mean_over_all_leads, abs=0.05), (
        "the offset must be the mean over the whole horizon, not over the three elapsed hours")
    early_only = float(np.mean([0.1 * (lead - 10) for lead in (10, 11, 12)]))
    assert abs(offsets.iloc[-1] - early_only) > 1.0, "and it must not be the elapsed-hours mean"


def test_a_run_enters_the_history_only_once_its_whole_horizon_is_observed():
    """Causality: the bias correcting an issue may not use an hour that has not happened yet."""
    frames = issue_frames(issues=20)
    index = pd.date_range("2025-02-20", periods=24 * 60, freq="h", tz="UTC")
    observed = pd.Series(10.0, index=index)
    offsets = post.rolling_bias_by_issue(frames, observed, minimum_pairs=1)
    first_issue = min(frames)
    assert offsets.loc[first_issue] == 0.0, "nothing has fully elapsed at the first issue"
    # the run issued at `first_issue` ends at run+59 h, so it may only enter an issue after that
    last_hour = max(frames[first_issue].index)
    usable_from = [issue for issue in sorted(frames) if issue > last_hour]
    assert offsets.loc[usable_from[0]] != 0.0
    assert all(offsets.loc[issue] == 0.0 for issue in sorted(frames) if issue <= last_hour)


def test_rolling_bias_is_estimated_only_on_hours_before_the_issue():
    frames = issue_frames(bias=1.5)
    index = pd.date_range("2025-02-20", periods=24 * 80, freq="h", tz="UTC")
    observed = pd.Series(10.0, index=index)
    offsets = post.rolling_bias_by_issue(frames, observed, minimum_pairs=48)

    assert offsets.iloc[0] == 0.0, "no history yet, so no correction is invented"
    assert offsets.iloc[-1] == pytest.approx(1.5, abs=1e-9)
    corrected = post.apply_bias_correction(frames, offsets)
    last = max(frames)
    assert corrected[last]["temp"].mean() == pytest.approx(10.0, abs=1e-9)
    assert corrected[last]["temp_bias_correction"].iloc[0] == pytest.approx(1.5)
    assert frames[last]["temp"].mean() == pytest.approx(11.5), "the input frames are not modified"


def test_rolling_bias_cannot_see_the_horizon_it_corrects():
    """A step change in the bias must show up only in later issues, never in the issue itself."""
    frames = issue_frames(bias=0.0, issues=60)
    step = pd.Timestamp("2025-04-01", tz="UTC")
    for issue_time, frame in frames.items():
        frame.loc[frame.index >= step, "temp"] = 14.0
    index = pd.date_range("2025-02-20", periods=24 * 80, freq="h", tz="UTC")
    observed = pd.Series(10.0, index=index)
    offsets = post.rolling_bias_by_issue(frames, observed, minimum_pairs=24)

    before = offsets[offsets.index < step]
    assert before.abs().max() < 1e-9, "the offset is 0 until the shifted hours are in the past"
    # the trailing window still holds one pre-step day at the last issue, so it approaches 4
    assert 3.5 < offsets.iloc[-1] < 4.0


def test_the_default_minimum_leaves_the_first_days_uncorrected():
    """With about 50 pairs per elapsed run, the default minimum must still demand roughly ten days before it
    corrects anything."""
    frames = issue_frames(bias=1.5, issues=40)
    index = pd.date_range("2025-02-20", periods=24 * 90, freq="h", tz="UTC")
    observed = pd.Series(10.0, index=index)
    offsets = post.rolling_bias_by_issue(frames, observed)          # the default

    uncorrected = int((offsets == 0.0).sum())
    assert 8 <= uncorrected <= 14, (
        f"{uncorrected} issues uncorrected; the default should cover roughly the first ten days, "
        f"not two ({post.MINIMUM_BIAS_PAIRS} pairs at ~50 per elapsed run)")
    assert offsets.iloc[-1] == pytest.approx(1.5, abs=1e-9)
