"""Geometry, splice, masks, invariants and persistence of the benchmark grid on synthetic data."""

import json
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from rec_forecasting_benchmark.benchmark.run import cell_runner, grid, invariants, masks, persistence

TIMEZONE = "Europe/Vienna"
LOOKBACK = 48


def make_spec(tmp_path=None, tiers=("analysis", "aifs")) -> dict:
    return dict(
        evaluation_window=dict(start="2025-03-01", end="2025-03-10"),
        timezone=TIMEZONE, horizon_hours=72, origin_step_hours=24, feature_lookback_hours=LOOKBACK,
        communities=[1, 2], targets=["consumption", "generation"],
        tiers=list(tiers), weather_columns=["temp", "grad"], forecast_splice_from_lead_hour=24,
        forecast_issue_local_hour=3, forecast_tier_root="unused", control_arm="xgboost",
        training_windows=dict(roster=["26w"],
                              control_family=["26w", {"label": "52w", "length": "52w",
                                                      "min_origin_date": "2025-12-01"}, "all"]),
        normalisations=dict(roster=["raw"], control_family=["raw", "per_meter"]),
        normalisation_windows=dict(per_meter=["26w"]),
        seeds=[1, 2, 3], seed_parameter="random_state",
        outage=dict(median_window_hours=168, min_periods=24, reporting_share=0.5),
        arm_config_pattern="config/journal_benchmark/arms/*/{config_stem}_{target}.yaml",
        arms={
            "seasonal_naive_168": dict(config_stem="seasonal_naive", stochastic=False, refit="none", covariates=False),
            "xgboost": dict(config_stem="xgboost", stochastic=True, refit="per_origin", covariates=True),
            "lightgbm": dict(config_stem="lightgbm", stochastic=True, refit="per_origin", covariates=True),
            "linear_interpolation": dict(config_stem="linear_interpolation", stochastic=False, refit="none",
                                         covariates=False, role="smoke_only"),
        },
        mlflow=dict(experiment_name="test"), predictions_root=str(tmp_path) if tmp_path else "unused",
    )


def make_synthetic(start="2024-11-01", end="2025-05-01"):
    """Hourly targets with a weekly cycle, weather encoding the row position, constant meter count"""
    hours = pd.date_range(start, end, freq="h", tz="UTC")
    position = np.arange(len(hours))
    hourly = pd.DataFrame({
        "time": hours,
        "consumption": 100.0 + 10.0 * np.sin(2 * np.pi * position / 168),
        "generation": np.clip(50.0 * np.sin(2 * np.pi * position / 24), 0, None),
        "reporting_count": 40.0,
    })
    weather = pd.DataFrame({"time": hours, "temp": 1000.0 + position, "grad": 2000.0 + position})
    return hourly, weather


def seasonal_naive_config(target_column="total_consumption") -> dict:
    return dict(model_type="SeasonalNaive", target_feature=target_column,
                model_params=dict(seasonal_period=168, fallback_period=24), train_window_size="672",
                x_features=["temp", "grad", "hour", "grad_lag_24h"])


def make_context(cell, spec, hourly, weather, forecast_frames, start, end, config=None,
                 model_params=None, **kwargs):
    config = config or seasonal_naive_config(cell_runner.TARGET_COLUMNS[cell.target])
    if model_params:
        config = dict(config, model_params=dict(config.get("model_params") or {}, **model_params))
    level = (kwargs.pop("window_level", None) or grid.all_window_levels(spec).get(cell.window)
             or grid.parse_window_level(cell.window))
    return cell_runner.build_cell_context(cell, spec, config, hourly, weather, forecast_frames, start, end,
                                          window_level=level, **kwargs)


def make_forecast_frames(hourly, spec, origins, temp_value=-1.0, drop_origins=()):
    """One frame per forecast issue covering horizon hours 24-71, marked by a constant temp"""
    frames = {}
    for origin in origins:
        if origin in drop_origins:
            continue
        issue = cell_runner.select_forecast_issue(origin, TIMEZONE, spec["forecast_issue_local_hour"])
        times = pd.date_range(origin.tz_convert("UTC") + pd.Timedelta(hours=24), periods=48, freq="h")
        frames[issue] = pd.DataFrame({"temp": temp_value, "grad": -2.0}, index=times)
    return frames


def cell_of(community_id=1, target="consumption", arm="seasonal_naive_168", tier="analysis", window="4w", seed=1,
            normalisation=grid.NORMALISATION_RAW):
    return grid.Cell(community_id, target, arm, tier, window, seed, normalisation)


def test_the_arm_config_path_finds_the_config_in_its_model_type_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = make_spec()
    (tmp_path / "config/journal_benchmark/arms/trees").mkdir(parents=True)
    (tmp_path / "config/journal_benchmark/arms/trees/xgboost_consumption.yaml").write_text("model_type: XGBoost\n")
    assert grid.arm_config_path(spec, "xgboost", "consumption").as_posix() == \
        "config/journal_benchmark/arms/trees/xgboost_consumption.yaml"
    missing = grid.arm_config_path(spec, "xgboost", "generation")
    assert not missing.exists() and missing.as_posix() == "config/journal_benchmark/arms/*/xgboost_generation.yaml"
    flat = dict(spec, arm_config_pattern="configs/{config_stem}_{target}.yaml")
    assert grid.arm_config_path(flat, "lightgbm", "generation").as_posix() == "configs/lightgbm_generation.yaml"


def test_an_arm_config_in_two_model_type_folders_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for folder in ("trees", "baselines"):
        (tmp_path / "config/journal_benchmark/arms" / folder).mkdir(parents=True)
        (tmp_path / "config/journal_benchmark/arms" / folder / "xgboost_consumption.yaml").write_text("a: 1\n")
    with pytest.raises(ValueError, match="matches 2 files"):
        grid.arm_config_path(make_spec(), "xgboost", "consumption")


def test_origins_are_local_midnights_24h_apart_across_dst():
    origins = cell_runner.enumerate_origins("2025-03-28", "2025-04-01", TIMEZONE)
    assert len(origins) == 5
    assert all(origin.hour == 0 and origin.minute == 0 for origin in origins)
    assert [str(origin.utcoffset()) for origin in origins] == ["1:00:00", "1:00:00", "1:00:00", "2:00:00", "2:00:00"]
    autumn = cell_runner.enumerate_origins("2025-10-25", "2025-10-27", TIMEZONE)
    assert [str(origin.utcoffset()) for origin in autumn] == ["2:00:00", "2:00:00", "1:00:00"]
    assert (autumn[2] - autumn[1]) == pd.Timedelta(hours=25)


def test_horizon_is_72_rows_from_the_local_midnight_also_on_a_dst_day():
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    context = make_context(cell_of(), spec, hourly, weather, None, "2025-03-30", "2025-03-30")
    origin = context.origins[0]
    inputs, reason = cell_runner.build_origin_inputs(context, origin)
    assert reason is None
    assert len(inputs.horizon_times_utc) == 72
    assert inputs.horizon_times_utc[0] == origin.tz_convert("UTC")
    assert inputs.horizon_times_utc[0].tz_convert(TIMEZONE).hour == 0
    assert inputs.horizon_times_utc[-1] - inputs.horizon_times_utc[0] == pd.Timedelta(hours=71)
    # the fit window is exactly the training window, the lookback sits in front of it as context
    assert len(inputs.x_fit) == 4 * 168
    assert len(inputs.prediction_input) == 4 * 168 + LOOKBACK + 72


def test_select_forecast_issue_is_0300_local_on_the_day_after_the_origin():
    origin = pd.Timestamp("2025-06-01", tz=TIMEZONE)
    issue = cell_runner.select_forecast_issue(origin, TIMEZONE, 3)
    assert issue == pd.Timestamp("2025-06-02 01:00", tz="UTC")
    winter = cell_runner.select_forecast_issue(pd.Timestamp("2025-12-01", tz=TIMEZONE), TIMEZONE, 3)
    assert winter == pd.Timestamp("2025-12-02 02:00", tz="UTC")


def test_splice_keeps_analysis_for_hours_0_to_23_and_forecast_from_hour_24():
    hourly, weather = make_synthetic()
    spec = make_spec()
    origins = cell_runner.enumerate_origins("2025-03-05", "2025-03-06", TIMEZONE)
    frames = make_forecast_frames(hourly, spec, origins)
    context = make_context(cell_of(tier="aifs"), spec, hourly, weather, frames, "2025-03-05", "2025-03-06")
    inputs, reason = cell_runner.build_origin_inputs(context, context.origins[0])
    assert reason is None
    horizon = inputs.prediction_input.iloc[-72:].reset_index(drop=True)
    analysis_temp = weather.set_index("time").loc[inputs.horizon_times_utc, "temp"].to_numpy()
    assert np.array_equal(horizon["temp"].to_numpy()[:24], analysis_temp[:24])
    assert (horizon["temp"].to_numpy()[24:] == -1.0).all()
    assert horizon["temp"].iloc[23] != -1.0 and horizon["temp"].iloc[24] == -1.0
    # the weather lag is re-engineered on the spliced series: at hour 24 it still reads analysis
    assert horizon["grad_lag_24h"].iloc[24] == weather.set_index("time").loc[inputs.horizon_times_utc[0], "grad"]
    assert horizon["grad_lag_24h"].iloc[48] == -2.0
    history = inputs.prediction_input.iloc[:-72]
    assert (history["temp"] >= 1000.0).all()

    analysis_context = make_context(cell_of(), spec, hourly, weather, frames, "2025-03-05", "2025-03-06")
    analysis_inputs, _ = cell_runner.build_origin_inputs(analysis_context, analysis_context.origins[0])
    assert np.array_equal(analysis_inputs.prediction_input.iloc[-72:]["temp"].to_numpy(), analysis_temp)


def test_forecast_gap_day_is_skipped_in_every_tier():
    hourly, weather = make_synthetic()
    spec = make_spec()
    origins = cell_runner.enumerate_origins("2025-03-05", "2025-03-07", TIMEZONE)
    frames = make_forecast_frames(hourly, spec, origins, drop_origins=(origins[1],))
    for tier in ("analysis", "aifs"):
        context = make_context(cell_of(tier=tier), spec, hourly, weather, frames, "2025-03-05", "2025-03-07")
        result = cell_runner.run_cell(context)
        assert result.skipped == [(origins[1], cell_runner.SKIP_FORECAST_GAP)]
        assert result.predictions["origin"].nunique() == 2


def test_null_analysis_weather_in_the_horizon_skips_the_origin_in_every_tier():
    """The null-weather rule is evaluated before the splice, so the forecast tier, whose own values
    would cover the null hours of lead days 2 and 3, drops exactly the same origins"""
    hourly, weather = make_synthetic()
    spec = make_spec()
    origins = cell_runner.enumerate_origins("2025-03-05", "2025-03-07", TIMEZONE)
    frames = make_forecast_frames(hourly, spec, origins)
    # a null 30 h after the second origin: inside its horizon and lead day 2 of the first, and in
    # lead day 1 of the third
    null_time = origins[1].tz_convert("UTC") + pd.Timedelta(hours=30)
    weather.loc[weather.time == null_time, "grad"] = np.nan

    skipped_by_tier = {}
    for tier in ("analysis", "aifs"):
        context = make_context(cell_of(tier=tier), spec, hourly, weather, frames, "2025-03-05", "2025-03-07")
        result = cell_runner.run_cell(context)
        skipped_by_tier[tier] = sorted((origin, reason) for origin, reason in result.skipped)
        spliced = [origin for origin, reason in result.skipped if reason == cell_runner.SKIP_NULL_WEATHER]
        assert set(spliced) == set(origins)
    assert skipped_by_tier["analysis"] == skipped_by_tier["aifs"]


def test_null_weather_inside_the_feature_lookback_skips_the_origin():
    """A null the horizon only sees through a lag feature skips the origin as well"""
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    origin = pd.Timestamp("2025-03-06", tz=TIMEZONE)
    null_time = origin.tz_convert("UTC") - pd.Timedelta(hours=24)
    weather.loc[weather.time == null_time, "grad"] = np.nan

    unguarded = make_context(cell_of(), spec, hourly, weather, None, "2025-03-06", "2025-03-06")
    unguarded.null_weather_origins = set()  # without the lookback rule: horizon weather columns only
    inputs, reason = cell_runner.build_origin_inputs(unguarded, origin)
    assert reason is None, "without the lookback rule the origin is admitted"
    assert inputs.prediction_input.iloc[-72:]["grad_lag_24h"].isna().sum() == 1, "and carries a NaN feature"

    guarded = make_context(cell_of(), spec, hourly, weather, None, "2025-03-06", "2025-03-06")
    _, reason = cell_runner.build_origin_inputs(guarded, origin)
    assert reason == cell_runner.SKIP_NULL_WEATHER
    assert masks.null_weather_origins(guarded.origins, guarded.time_index,
                                      masks.null_weather_hours(guarded.frame, spec["weather_columns"]),
                                      72, LOOKBACK) == {origin}


def test_origin_admission_is_arm_independent_and_the_fit_keeps_the_whole_window():
    """One grid wide history requirement admits the same origins for every arm; each arm still fits on `window` rows"""
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    long_feature = dict(seasonal_naive_config(),
                        x_features=["temp", "grad", "total_consumption_lag_48h", "grad_lag_24h"])
    short = make_context(cell_of(), spec, hourly, weather, None, "2025-03-01", "2025-03-05")
    long = make_context(cell_of(), spec, hourly, weather, None, "2025-03-01", "2025-03-05", config=long_feature)
    assert short.arm_nan_cutoff == 24 and long.arm_nan_cutoff == 48
    assert short.feature_lookback_hours == long.feature_lookback_hours == LOOKBACK
    assert cell_runner.run_cell(short).skipped == cell_runner.run_cell(long).skipped
    for context in (short, long):
        inputs, _ = cell_runner.build_origin_inputs(context, context.origins[0])
        assert len(inputs.x_fit) == 4 * 168 == cell_runner.run_cell(context).cost["n_fit_rows"]
    with pytest.raises(ValueError, match="shorter than the arm's own"):
        make_context(cell_of(), spec, hourly, weather, None, "2025-03-01", "2025-03-05", config=long_feature,
                     feature_lookback_hours=24)


def test_outage_mask_flags_hours_below_half_the_trailing_median_and_skips_the_horizon():
    count = pd.Series(40.0, index=range(600))
    count.iloc[300:303] = 10.0
    count.iloc[400] = 21.0
    count.iloc[5] = np.nan
    outage = masks.outage_hours(count, 168, 24, 0.5)
    assert outage.dtype == bool
    assert list(np.flatnonzero(outage.to_numpy())) == [300, 301, 302]
    assert masks.horizon_contains_outage(outage.to_numpy(), 229, 72)
    assert not masks.horizon_contains_outage(outage.to_numpy(), 228, 72)

    hourly, weather = make_synthetic()
    outage_time = pd.Timestamp("2025-03-06 12:00", tz="UTC")
    hourly.loc[hourly.time == outage_time, "reporting_count"] = 5.0
    spec = make_spec(tiers=("analysis",))
    context = make_context(cell_of(), spec, hourly, weather, None, "2025-03-03", "2025-03-08")
    result = cell_runner.run_cell(context)
    skipped = {origin.strftime("%Y-%m-%d"): reason for origin, reason in result.skipped}
    assert skipped == {"2025-03-04": cell_runner.SKIP_OUTAGE, "2025-03-05": cell_runner.SKIP_OUTAGE,
                       "2025-03-06": cell_runner.SKIP_OUTAGE}
    assert result.predictions["origin"].nunique() == 3


def test_null_truth_history_and_data_end_are_recorded_per_origin():
    hourly, weather = make_synthetic()
    hourly.loc[hourly.time == pd.Timestamp("2025-03-05 03:00", tz="UTC"), "consumption"] = np.nan
    spec = make_spec(tiers=("analysis",))
    context = make_context(cell_of(), spec, hourly, weather, None, "2025-03-04", "2025-05-02")
    result = cell_runner.run_cell(context)
    skipped = {origin.strftime("%Y-%m-%d"): reason for origin, reason in result.skipped}
    assert skipped == {
        "2025-03-04": cell_runner.SKIP_NULL_TRUTH, "2025-03-05": cell_runner.SKIP_NULL_TRUTH,
        # the same null hour is the seasonal naive's source 168 h later, for the three origins
        # whose horizon covers it; the arm refuses to substitute another lag, so the origin goes
        "2025-03-10": cell_runner.SKIP_NULL_SEASONAL_SOURCE,
        "2025-03-11": cell_runner.SKIP_NULL_SEASONAL_SOURCE,
        "2025-03-12": cell_runner.SKIP_NULL_SEASONAL_SOURCE,
        "2025-04-29": cell_runner.SKIP_HORIZON_BEYOND_DATA, "2025-04-30": cell_runner.SKIP_HORIZON_BEYOND_DATA,
        "2025-05-01": cell_runner.SKIP_HORIZON_BEYOND_DATA, "2025-05-02": cell_runner.SKIP_ORIGIN_NOT_IN_DATA,
    }
    assert result.predictions["origin"].nunique() == 60 - 9  # three more origins lose the seasonal source

    short_history = cell_of(window="20w")
    context = make_context(short_history, spec, hourly, weather, None, "2025-03-04", "2025-04-10")
    result = cell_runner.run_cell(context)
    skipped = {origin.strftime("%Y-%m-%d"): reason for origin, reason in result.skipped}
    assert skipped["2025-03-04"] == cell_runner.SKIP_INSUFFICIENT_HISTORY
    assert "2025-04-01" not in skipped
    # 20 w + the 48 h grid lookback before the first origin of the synthetic series
    assert result.skipped_counts()[cell_runner.SKIP_INSUFFICIENT_HISTORY] == 20


def test_a_gap_in_the_fit_window_reaches_the_direct_arms_as_a_contiguous_frame():
    """The runner filters null rows for the row-independent learners and must not hand that
    filtered frame to an arm that cuts the window by position - it would misalign silently."""
    hourly, weather = make_synthetic()
    gap = pd.Timestamp("2025-03-05 03:00", tz="UTC")  # 480 h back, clear of [p-168, p-96]
    hourly.loc[hourly.time == gap, "consumption"] = np.nan
    spec = make_spec(tiers=("analysis",))
    context = make_context(cell_of(), spec, hourly, weather, None, "2025-03-25", "2025-03-26")
    inputs, reason = cell_runner.build_origin_inputs(context, pd.Timestamp("2025-03-25 00:00", tz="UTC"))
    assert reason is None

    assert len(inputs.x_fit_window) == context.window_hours, "the contiguous view keeps every hour"
    assert inputs.y_fit_window[context.target_column].isna().sum() == 1, "including the null one"
    assert len(inputs.x_fit) == len(inputs.x_fit_window) - 1, "the filtered view drops it"

    class PositionBased:
        requires_contiguous_fit_frame = True

    class RowIndependent:
        requires_contiguous_fit_frame = False

    assert cell_runner.fit_frame_for(PositionBased(), inputs)[0] is inputs.x_fit_window
    assert cell_runner.fit_frame_for(RowIndependent(), inputs)[0] is inputs.x_fit
    # and each view carries the timestamps of its own rows
    assert len(inputs.fit_window_times) == len(inputs.x_fit_window)
    assert len(inputs.fit_times) == len(inputs.x_fit)
    assert cell_runner.fit_frame_for(PositionBased(), inputs)[2] is inputs.fit_window_times


def test_seasonal_naive_cell_reproduces_the_lag_168_truth():
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    context = make_context(cell_of(), spec, hourly, weather, None, "2025-03-01", "2025-03-03")
    result = cell_runner.run_cell(context)
    assert result.cost["n_origins_scored"] == 3 and result.cost["n_fits"] == 1
    assert list(result.predictions.columns) == persistence.PREDICTION_COLUMNS
    assert (result.predictions["lead_hour"].to_numpy() == np.tile(np.arange(72), 3)).all()
    assert not result.predictions["failed"].any()
    np.testing.assert_allclose(result.predictions["prediction"], result.predictions["truth"])


def test_per_meter_normalisation_fits_normalised_and_persists_raw_kwh():
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    raw = cell_runner.run_cell(make_context(cell_of(), spec, hourly, weather, None, "2025-03-01", "2025-03-02"))
    per_meter_cell = cell_of(normalisation=grid.NORMALISATION_PER_METER)
    context = make_context(per_meter_cell, spec, hourly, weather, None, "2025-03-01", "2025-03-02")
    inputs, _ = cell_runner.build_origin_inputs(context, context.origins[0])
    assert inputs.denominator == 40.0
    assert np.isclose(inputs.y_fit["total_consumption"].iloc[-1] * 40.0,
                      context.frame["total_consumption"].iloc[
                          context.time_index.get_indexer([context.origins[0].tz_convert("UTC")])[0] - 1])
    scaled = cell_runner.run_cell(context)
    # the seasonal naive is scale equivariant, so the raw kWh predictions must come back identical
    np.testing.assert_allclose(scaled.predictions["prediction"], raw.predictions["prediction"])
    np.testing.assert_allclose(scaled.predictions["truth"], raw.predictions["truth"])
    assert (scaled.predictions["normalisation"] == "per_meter").all()
    assert scaled.cost["normalisation"] == "per_meter"


def test_fit_failure_retries_once_and_then_records_the_origin_failed_without_a_prediction(monkeypatch):
    """No substitute value: after one retry a failing origin is stored with a NaN prediction and
    `failed=True`, never filled from another arm; a NaN cannot be scored as the arm's forecast."""
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    context = make_context(cell_of(arm="xgboost"), spec, hourly, weather, None, "2025-03-01", "2025-03-02")
    original_fit = cell_runner.fit_arm

    calls = {"n": 0}

    def fail_every_time(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("arm exploded")

    monkeypatch.setattr(cell_runner, "fit_arm", fail_every_time)
    result = cell_runner.run_cell(context)
    assert calls["n"] == 4, "two origins, each tried twice"
    assert result.cost["n_failed_origins"] == 2 and result.cost["n_retries"] == 2
    assert result.predictions["failed"].all()
    assert result.predictions["retried"].all()
    assert result.predictions["prediction"].isna().all()
    assert result.predictions["truth"].notna().all()
    assert (result.predictions["model_class"] == "failed").all()
    assert (result.predictions["device"] == str(
        context.model_config["model_params"].get("device", "cpu"))).all()

    calls["n"] = 0

    def fail_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(cell_runner, "fit_arm", fail_once)
    retried = cell_runner.run_cell(context)
    assert retried.cost["n_retries"] == 1 and retried.cost["n_failed_origins"] == 0
    assert not retried.predictions["failed"].any()
    assert retried.predictions["prediction"].notna().all()
    first_origin = retried.predictions["origin"] == retried.predictions["origin"].min()
    assert retried.predictions.loc[first_origin, "retried"].all()
    assert not retried.predictions.loc[~first_origin, "retried"].any()


def test_leakage_probe_and_seed_determinism_on_the_seasonal_naive():
    """The leakage probe needs a positive control: noise in the recent target history must
    *change* the prediction, otherwise the probe has no power and the two zeros below prove
    nothing. Asserting `leakage["passes"]` alone is the implementation grading itself, and the
    weather zero is true by construction for this weather-free arm."""
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    context = make_context(cell_of(), spec, hourly, weather, None, "2025-03-01", "2025-03-03")
    leakage = invariants.check_leakage_by_substitution(context)

    assert leakage[cell_runner.PERTURB_HISTORY_NOISE] > 0.0, (
        "the seasonal naive reads y[t-168], so noise in the last week of history must move it; "
        "a probe that cannot detect that cannot detect a leak either")
    assert leakage["probe_has_power"] is True
    assert leakage[cell_runner.PERTURB_TARGET_NOISE] == 0.0, "the horizon target must be invisible"
    assert leakage[cell_runner.PERTURB_WEATHER_SHUFFLE] == 0.0, "and this arm has no weather"
    assert leakage["passes"]
    determinism = invariants.check_seed_determinism(context)
    assert determinism["passes"] and determinism["n_rows"] == 144


def test_common_sample_report_has_the_control_and_the_intersection_level():
    """The common-sample report has a control row and an intersection row, per normalisation."""
    def frame(origins, arm, tier="analysis", window="26w", normalisation="raw"):
        rows = []
        for origin in origins:
            for lead_hour in range(3):
                rows.append(dict(origin=pd.Timestamp(origin, tz="UTC"),
                                 time=pd.Timestamp(origin, tz="UTC") + pd.Timedelta(hours=lead_hour),
                                 lead_hour=lead_hour, community_id=1, target="consumption", arm=arm, tier=tier,
                                 window=window, normalisation=normalisation, seed=1, prediction=1.0, truth=1.0))
        return pd.DataFrame(rows)

    days = ["2025-03-01", "2025-03-02", "2025-03-03"]
    report = invariants.common_sample_report(
        [frame(days, "xgboost"), frame(days[:2], "ridge"), frame(days, "lightgbm")], control_arm="xgboost")
    control = report[report.level == "control"].iloc[0]
    intersection = report[report.level == "intersection"].iloc[0]
    assert control.kept_quadruples == 3 and control.removed_quadruples == 0 and control.tiers == "analysis"
    assert intersection.kept_quadruples == 2 and intersection.removed_quadruples == 1
    assert set(report.normalisation) == {"raw"}

    with_per_meter = invariants.common_sample_report(
        [frame(days, "xgboost"), frame(days[:1], "xgboost", normalisation="per_meter")], control_arm="xgboost")
    assert set(with_per_meter.normalisation) == {"raw", "per_meter"}
    assert with_per_meter.set_index("normalisation").kept_quadruples.to_dict() == {"raw": 3, "per_meter": 1}


def test_predictions_land_in_the_hash_directory_and_a_stale_table_is_quarantined(tmp_path):
    """A smoke run cannot overwrite or silently join the tables of another grid"""
    hourly, weather = make_synthetic()
    spec = make_spec(tmp_path, tiers=("analysis",))
    cell = cell_of(target="generation")
    context = make_context(cell, spec, hourly, weather, None, "2025-03-01", "2025-03-02")
    result = cell_runner.run_cell(context)
    path = persistence.write_cell(tmp_path, cell, result.predictions, result.cost, result.skipped_counts(),
                                  "abc123", result.skipped)
    assert path == tmp_path / "abc123" / f"{cell.cell_id}.parquet"
    assert persistence.cell_is_complete(tmp_path, cell.cell_id, "abc123")
    assert not persistence.cell_is_complete(tmp_path, cell.cell_id, "other")
    assert persistence.sidecar_path(tmp_path, cell.cell_id, "abc123").exists()

    stale_directory = tmp_path / "def456"
    stale_directory.mkdir()
    shutil.copy(path, stale_directory / f"{cell.cell_id}.parquet")
    assert persistence.stored_hash(stale_directory / f"{cell.cell_id}.parquet") == "abc123"
    persistence.write_cell(tmp_path, cell, result.predictions, result.cost, {}, "def456")
    quarantined = list((tmp_path / persistence.QUARANTINE_DIRECTORY).glob("*.parquet"))
    assert len(quarantined) == 1 and "abc123" in quarantined[0].name
    assert persistence.stored_hash(stale_directory / f"{cell.cell_id}.parquet") == "def456"

    index = persistence.write_cell_index(tmp_path, "abc123", [dict(cell_id=cell.cell_id, status="run")])
    assert index == tmp_path / "abc123" / persistence.CELL_INDEX_FILE


def test_parquet_round_trip_and_schema(tmp_path):
    hourly, weather = make_synthetic()
    spec = make_spec(tmp_path, tiers=("analysis",))
    cell = cell_of(target="generation")
    context = make_context(cell, spec, hourly, weather, None, "2025-03-01", "2025-03-02")
    result = cell_runner.run_cell(context)
    path = persistence.write_cell(tmp_path, cell, result.predictions, result.cost, result.skipped_counts(),
                                  "abc123", result.skipped)
    frame, info = persistence.read_cell(path)
    assert list(frame.columns) == persistence.PREDICTION_COLUMNS
    assert str(frame["origin"].dtype) == "datetime64[ns, UTC]" and str(frame["time"].dtype) == "datetime64[ns, UTC]"
    assert str(frame["failed"].dtype) == "bool" and str(frame["normalisation"].dtype) == "string"
    np.testing.assert_array_equal(frame["prediction"].to_numpy(), result.predictions["prediction"].to_numpy())
    assert frame["window"].iloc[0] == "4w" and frame["target"].iloc[0] == "generation" and frame["seed"].iloc[0] == 1
    assert info["spec_hash"] == "abc123" and info["cell"] == cell.as_dict()
    assert set(persistence.COST_KEYS) <= set(info["cost"])
    assert pq.read_schema(path).metadata[persistence.METADATA_SPEC_HASH] == b"abc123"

    empty_path = persistence.write_cell(tmp_path, grid.Cell(2, "generation", "xgboost", "aifs", "52w", 2),
                                        pd.DataFrame(), result.cost, {"outage_in_horizon": 3}, "h")
    empty_frame, empty_info = persistence.read_cell(empty_path)
    assert empty_frame.empty and list(empty_frame.columns) == persistence.PREDICTION_COLUMNS
    assert empty_info["skipped_counts"] == {"outage_in_horizon": 3}


def test_cell_enumeration_windows_normalisations_seeds_and_only_filter():
    spec = make_spec()
    cells = grid.enumerate_cells(spec)
    table = grid.cells_table(cells)
    per_arm = table.groupby("arm").size().to_dict()
    # weather free arms run in the analysis tier only; the control carries the window and normalisation family
    assert per_arm == {"seasonal_naive_168": 2 * 2 * 1 * 1 * 1,
                       "xgboost": 2 * 2 * 2 * (3 + 1) * 3,
                       "lightgbm": 2 * 2 * 2 * 1 * 3}
    assert set(table[table.arm == "seasonal_naive_168"].tier) == {"analysis"}
    assert set(table[table.arm == "xgboost"].normalisation) == {"raw", "per_meter"}
    assert set(table[(table.arm == "xgboost") & (table.normalisation == "per_meter")].window) == {"26w"}
    assert "linear_interpolation" not in per_arm
    assert [cell.community_id for cell in cells] == sorted(cell.community_id for cell in cells)

    aliases = pd.DataFrame(grid.alias_records(spec, cells))
    assert set(aliases.arm) == {"seasonal_naive_168"} and set(aliases.tier) == {"aifs"}
    assert len(aliases) == 4 and aliases.alias_of.str.contains("_analysis_").all()

    only = grid.enumerate_cells(spec, "community_id=2;arm=xgboost,seasonal_naive_168;tier=analysis;seed=1;"
                                      "window=26w;normalisation=raw")
    assert {cell.arm for cell in only} == {"xgboost", "seasonal_naive_168"}
    assert len(only) == 2 * 2
    smoke = grid.enumerate_cells(spec, "arm=linear_interpolation")
    assert len(smoke) == 4
    overridden = grid.enumerate_cells(spec, "arm=seasonal_naive_168;target=consumption", communities_override=[3],
                                      windows_override=["26w"])
    assert [(cell.community_id, cell.window) for cell in overridden] == [(3, "26w")]
    assert grid.window_hours("26w") == 4368 and grid.window_hours("all") is None and grid.window_hours("48h") == 48
    with pytest.raises(ValueError):
        grid.parse_only("colour=red")


def test_window_levels_carry_a_label_a_length_per_target_and_a_minimum_origin():
    level = grid.parse_window_level({"label": "cp", "consumption": "336h", "generation": "504h"})
    assert level["label"] == "cp"
    assert grid.level_hours(level, "consumption") == 336 and grid.level_hours(level, "generation") == 504
    plain = grid.parse_window_level("26w")
    assert plain["label"] == "26w" and grid.level_hours(plain, "generation") == 4368
    assert grid.parse_window_level("all")["lengths"] == {"*": "all"}
    assert grid.level_hours(grid.parse_window_level("all"), "consumption") is None

    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    spec["training_windows"]["roster"] = [{"label": "cp", "consumption": "336h", "generation": "504h"}]
    cell = cell_of(window="cp")
    context = make_context(cell, spec, hourly, weather, None, "2025-03-01", "2025-03-02")
    assert context.window_hours == 336
    result = cell_runner.run_cell(context)
    assert result.cost["n_fit_rows"] == 336 and result.cost["window_length"] == "336h"
    assert (result.predictions["window"] == "cp").all()
    generation = make_context(cell_of(target="generation", window="cp"), spec, hourly, weather, None,
                              "2025-03-01", "2025-03-02")
    assert generation.window_hours == 504


def test_min_origin_date_of_a_window_level_restricts_its_origins():
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    spec["training_windows"]["roster"] = [{"label": "late", "length": "4w", "min_origin_date": "2025-03-03"}]
    context = make_context(cell_of(window="late"), spec, hourly, weather, None, "2025-03-01", "2025-03-04")
    result = cell_runner.run_cell(context)
    assert result.skipped_counts() == {cell_runner.SKIP_BEFORE_MIN_ORIGIN: 2}
    assert result.predictions["origin"].dt.tz_convert(TIMEZONE).dt.strftime("%Y-%m-%d").unique().tolist() == \
        ["2025-03-03", "2025-03-04"]


def test_spec_hash_covers_the_cell_determining_keys_only():
    spec = make_spec()
    cell = cell_of(arm="xgboost", window="26w")
    level = grid.window_level_for(spec, "26w")
    base = grid.spec_hash(spec, cell, "config text", "2025-03-01", "2025-03-10", level, None)
    assert base == grid.spec_hash(spec, cell, "config text", "2025-03-01", "2025-03-10", level, None)
    unrelated = dict(spec, communities=[7, 8], seeds=[1, 2, 3, 4], targets=["consumption"],
                     predictions_root="elsewhere", mlflow=dict(experiment_name="other"))
    assert base == grid.spec_hash(unrelated, cell, "config text", "2025-03-01", "2025-03-10", level, None)
    assert base != grid.spec_hash(spec, cell, "config text", "2025-03-02", "2025-03-10", level, None)
    assert base != grid.spec_hash(spec, cell, "other text", "2025-03-01", "2025-03-10", level, None)
    assert base != grid.spec_hash(spec, cell, "config text", "2025-03-01", "2025-03-10", level, "cuda")
    assert base != grid.spec_hash(spec, grid.Cell(1, "consumption", "xgboost", "analysis", "26w", 1, "per_meter"),
                                  "config text", "2025-03-01", "2025-03-10", level, None)
    assert base != grid.spec_hash(dict(spec, feature_lookback_hours=72), cell, "config text", "2025-03-01",
                                  "2025-03-10", level, None)
    other_level = grid.window_level_for(spec, "52w")
    assert base != grid.spec_hash(spec, cell, "config text", "2025-03-01", "2025-03-10", other_level, None)


def test_an_arm_can_restrict_itself_to_one_target_and_one_window():
    """SARIMAX restricted to the consumption target and to one training window"""
    spec = make_spec()
    spec["training_windows"]["roster"] = ["26w", {"label": "cp", "length": "336h"}]
    spec["arms"]["sarimax"] = dict(config_stem="sarimax", stochastic=False, refit="per_origin",
                                   covariates=True, targets=["consumption"], windows=["cp"])
    cells = grid.enumerate_cells(spec)
    sarimax = [cell for cell in cells if cell.arm == "sarimax"]

    assert sarimax, "the restricted arm must still be enumerated"
    assert {cell.target for cell in sarimax} == {"consumption"}
    assert {cell.window for cell in sarimax} == {"cp"}
    assert {cell.window for cell in cells if cell.arm == "lightgbm"} == {"26w", "cp"}


def test_an_unrestricted_arm_runs_every_target_and_window():
    spec = make_spec()
    spec["training_windows"]["roster"] = ["26w", {"label": "cp", "length": "336h"}]
    cells = [cell for cell in grid.enumerate_cells(spec) if cell.arm == "lightgbm"]
    assert {cell.target for cell in cells} == {"consumption", "generation"}
    assert {cell.window for cell in cells} == {"26w", "cp"}


def test_a_window_restriction_the_grid_cannot_serve_is_an_error():
    spec = make_spec()
    spec["arms"]["sarimax"] = dict(config_stem="sarimax", stochastic=False, refit="per_origin",
                                   covariates=True, windows=["cp"])
    with pytest.raises(ValueError, match="none of which the grid runs"):
        grid.enumerate_cells(spec)


def test_the_run_environment_records_interpreter_commit_and_libraries(tmp_path):
    path = persistence.write_run_environment(tmp_path, "abc123", extra={"cells": 7})
    written = json.loads(path.read_text())

    assert written["grid_hash"] == "abc123"
    assert written["python"].startswith("3.")
    assert written["cells"] == 7
    assert written["packages"]["numpy"]
    assert "git_dirty" in written


def test_a_changed_library_version_is_kept_next_to_the_new_one(tmp_path, monkeypatch):
    persistence.write_run_environment(tmp_path, "abc123")
    monkeypatch.setattr(persistence, "PROVENANCE_PACKAGES", ["numpy", "a-package-that-is-not-installed"])
    path = persistence.write_run_environment(tmp_path, "abc123")
    written = json.loads(path.read_text())

    assert written["previous_environments"], "the earlier environment must survive in the file"
    assert written["packages"]["a-package-that-is-not-installed"] is None


def _index_writer(arguments):
    """Module level so it can be pickled for the process pool"""
    import sys
    sys.path[:0] = ["src"]
    from rec_forecasting_benchmark.benchmark.run.persistence import write_cell_index
    root, worker, n_cells = arguments
    for index in range(n_cells):
        write_cell_index(root, "hash", [dict(cell_id=f"w{worker}_c{index}", status="run",
                                             alias_of=None, spec_hash="x", path=f"p{index}")])
    return worker


def test_the_cell_index_survives_four_concurrent_writers(tmp_path):
    """Several processes may write to one predictions root. A lock-free read-modify-write of one csv
    loses rows, and a reader that catches a half-written file raises EmptyDataError instead of seeing
    the old or the new index."""
    import multiprocessing

    workers, cells_each = 4, 30
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        pool.map(_index_writer, [(str(tmp_path), worker, cells_each) for worker in range(workers)])

    index = pd.read_csv(tmp_path / "hash" / "cell_index.csv")
    assert len(index) == workers * cells_each, f"lost {workers * cells_each - len(index)} rows"
    assert index.cell_id.nunique() == workers * cells_each
    assert not list((tmp_path / "hash").glob("*.tmp")), "no temporary file may survive"


def test_every_row_records_the_device_and_the_model_class_that_actually_ran():
    """Provenance has to come off the fitted model, not off the config that asked for it: the config
    is a request, and an arm may run on another device than requested."""
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    context = make_context(cell_of(), spec, hourly, weather, None, "2025-03-01", "2025-03-03")
    result = cell_runner.run_cell(context)

    assert result.predictions["device"].nunique() == 1
    assert result.predictions["model_class"].nunique() == 1
    # the seasonal naive arm is not a torch module, so the configured device is what is recorded
    assert result.predictions["device"].iloc[0] == str(
        context.model_config["model_params"].get("device", "cpu"))
    assert result.predictions["model_class"].iloc[0] not in ("", None, "failed")
    assert not result.predictions["retried"].any()


def test_a_failed_row_is_labelled_failed_not_with_the_arm_that_failed():
    """The positive control: when the model is gone, the row must say so rather than inherit a name.

    Without this a missing model is invisible in the artefact.
    """
    hourly, weather = make_synthetic()
    spec = make_spec(tiers=("analysis",))
    context = make_context(cell_of(), spec, hourly, weather, None, "2025-03-01", "2025-03-03")

    device, model_class = cell_runner.model_provenance(None, context)
    assert model_class == "failed"
    assert device == str(context.model_config["model_params"].get("device", "cpu"))

    # and a real model must NOT be labelled failed
    class PretendModel:
        pass

    _, real_class = cell_runner.model_provenance(PretendModel(), context)
    assert real_class == "PretendModel"


def test_no_stand_in_arm_is_left_in_the_cell_runner():
    for name in ("FALLBACK_ARM", "FALLBACK_MODEL_TYPE", "FALLBACK_PARAMS", "build_fallback_model"):
        assert not hasattr(cell_runner, name), name
