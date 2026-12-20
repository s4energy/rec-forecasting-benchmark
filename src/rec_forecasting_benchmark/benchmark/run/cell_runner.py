"""Runs one cell of the benchmark grid over every origin of the evaluation window.

Per origin: the fit rows are the last `window` hours before the origin, preceded by the grid wide
feature lookback that only feeds the engineered features, the arm is built and fitted as its refit
policy says, the horizon features are re-engineered on a window whose hours 24-71 carry the tier's
weather (`splice_forecast_weather`), the target derived features of the horizon are blanked, and the
arm predicts the 72 h recursively from that input.

Origins are local midnights 24 h apart. The horizon is 72 consecutive hourly rows from the origin; on
a DST day it therefore ends an hour before or after midnight. **Every origin criterion is arm and
tier independent**: null truth, outage hour, null analysis weather inside the horizon or inside the
feature lookback before it, a missing forecast run, and the history the longest feature of the grid
needs. Two exceptions are arm specific: an arm's own `min_origin_date` and the climatology arm's
null-source skip. Both only shrink that arm's origin set, and scoring restricts every contrast to the
origins all of its cells produced.

A fit or a prediction that raises is retried once; if it raises again the origin is recorded with a
NaN prediction, `failed=True` and model class `failed`. No substitute value is written (neither another
arm's values nor a fill), and scoring drops a failed origin from every contrast. One arm never aborts
the grid.
"""

import copy
import dataclasses
import json
import logging
import os
import time

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run.data_loading import TARGET_COLUMNS, build_modelling_frame
from rec_forecasting_benchmark.benchmark.run.grid import (
    ANALYSIS_TIER,
    NORMALISATION_PER_METER,
    Cell,
    arm_min_origin_date,
    arm_training_weather,
    forecast_gap_columns,
    level_hours,
    window_level_for,
)
from rec_forecasting_benchmark.benchmark.run.masks import (
    forecast_gap_origins,
    horizon_contains_outage,
    null_weather_hours,
    null_weather_origins,
    outage_hours,
    require_forecast_columns,
)
from rec_forecasting_benchmark.benchmark.run.training_weather import (TRAINING_ISSUE_COLUMN, TrainingWeatherLeak,
                                                                      assert_causal)
from rec_forecasting_benchmark.data_preprocessing.train_test_split import set_test_values_to_nan
from rec_forecasting_benchmark.feature_engineering import (apply_feature_engineering, get_required_nan_cutoff,
                                                           parse_features)
from rec_forecasting_benchmark.model_loading import build_model_from_config
from rec_forecasting_benchmark.models.climatology_model import DEFAULT_WINDOW_DAYS, LOCAL_TIMEZONE, profile_for_origin

LOGGER = logging.getLogger("benchmark.run.cell_runner")
HOURLY = pd.Timedelta(hours=1)
MINIMUM_TRAINING_ROWS = 168
DENOMINATOR_WINDOW_HOURS = 168
REFIT_PER_ORIGIN = "per_origin"
REFIT_NONE = "none"
REFIT_EVERY_K = "every_k"
REFIT_EVERY_K_KEY = "refit_every_origins"
THREAD_PARAMETERS = ("nthread", "n_jobs", "thread_count")
FAILED_MODEL_CLASS = "failed"
FIT_RETRIES = 1

SKIP_ORIGIN_NOT_IN_DATA = "origin_not_in_data"
SKIP_INSUFFICIENT_HISTORY = "insufficient_history"
SKIP_HORIZON_BEYOND_DATA = "horizon_beyond_data"
SKIP_NULL_TRUTH = "null_truth_in_horizon"
SKIP_NULL_WEATHER = "null_weather_in_horizon"
SKIP_OUTAGE = "outage_in_horizon"
SKIP_FORECAST_GAP = "forecast_gap_day"
SKIP_TOO_FEW_TRAINING_ROWS = "too_few_training_rows"
SKIP_NULL_SEASONAL_SOURCE = "null_seasonal_source"
# the seasonal naive reads y[t - 168] for every horizon hour and does not replace a null by another lag,
# so a null there is a property of the community's data and drops the origin for every arm alike, the
# way a null truth does. m matches the MASE denominator.
SEASONAL_SOURCE_LAG_HOURS = 168
SKIP_BEFORE_MIN_ORIGIN = "before_window_min_origin_date"
# the climatology reference returns NaN for an hour with a missing observation in its 7 day window; unlike
# the weekly naive's null source this skip applies to the climatology arm only, so no other arm's origin set moves
SKIP_NULL_CLIMATOLOGY_SOURCE = "null_climatology_source"
CLIMATOLOGY_MODEL_TYPE = "Climatology"
CLIMATOLOGY_LOOKBACK_MARGIN_DAYS = 3

PERTURB_TARGET_NOISE = "noise_horizon_target"
PERTURB_HISTORY_NOISE = "history_target_noise"
HISTORY_NOISE_HOURS = 168
PERTURB_WEATHER_SHUFFLE = "shuffle_future_weather"


class ArmCannotHonourCell(Exception):
    """The cell asks the arm for something it cannot do - not a fit failure, a configuration error.

    It must never reach the retry-then-failed path: a cell of 100 % failed origins looks like a
    very bad arm, not like a misconfiguration.
    """


class ArmNotInRegistry(ValueError):
    """The arm's model_type is not known to `build_model_from_config`"""


@dataclasses.dataclass
class OriginInputs:
    """Fit rows, prediction input and truth of one origin, built by `build_origin_inputs`.

    Attributes:
        origin: forecast origin, local midnight (tz-aware, the grid's time zone).
        x_fit, y_fit: fit rows with a finite target and finite numeric features (row-independent arms).
        x_fit_window, y_fit_window: every hour of the training window, gaps included (arms that cut the
            window by position and mask gaps themselves, `requires_contiguous_fit_frame`).
        fit_times, fit_window_times: UTC timestamps of the rows of the two fit views.
        prediction_input: history rows (features and target) followed by the horizon feature rows, whose
            target-derived features are blanked.
        horizon_times_utc: the `horizon_hours` hourly UTC timestamps from the origin on.
        truth: observed target over the horizon, in kWh.
        denominator: per-meter normalisation constant of the origin; 1.0 for raw cells.
    """

    origin: pd.Timestamp
    x_fit: pd.DataFrame
    y_fit: pd.DataFrame
    x_fit_window: pd.DataFrame
    y_fit_window: pd.DataFrame
    fit_times: pd.DatetimeIndex
    fit_window_times: pd.DatetimeIndex
    prediction_input: pd.DataFrame
    horizon_times_utc: pd.DatetimeIndex
    truth: np.ndarray
    denominator: float = 1.0


@dataclasses.dataclass
class CellContext:
    """Everything one cell needs for every origin: the prepared arm config, the modelling frame and the
    origin-independent masks; built by `build_cell_context`."""

    cell: Cell
    arm_spec: dict
    model_config: dict
    target_column: str
    frame: pd.DataFrame
    time_index: pd.DatetimeIndex
    parsed_features: list
    arm_nan_cutoff: int
    feature_lookback_hours: int
    x_feature_names: list[str]
    weather_columns: list[str]
    horizon_hours: int
    splice_from_lead_hour: int
    window_level: dict
    window_hours: int | None
    timezone: str
    origins: pd.DatetimeIndex
    outage: np.ndarray
    null_weather_origins: set
    minimum_origin: pd.Timestamp | None
    forecast_frames: dict | None
    forecast_issue_local_hour: int
    forecast_gap_origins: set
    forecast_gap_rule_applied: bool
    n_threads: int
    # MOS arms (`training_weather` on the arm): the forecast-tier series that replaces the analysis
    # weather of the history rows, aligned to `time_index`, the issue each hour came from, and the
    # lead day. All None for every other arm, which is what keeps their inputs untouched.
    training_weather_values: dict[str, np.ndarray] | None = None
    training_weather_issue: np.ndarray | None = None
    training_weather_lead_day: int | None = None


@dataclasses.dataclass
class CellResult:
    """Output of `run_cell`: the prediction rows (`persistence.PREDICTION_COLUMNS`), the cost record,
    the skipped origins with their reason and the number of origins of the evaluation window."""

    predictions: pd.DataFrame
    cost: dict
    skipped: list[tuple[pd.Timestamp, str]]
    n_origins: int

    def skipped_counts(self) -> dict[str, int]:
        """Number of skipped origins per skip reason."""
        counts = {}
        for _, reason in self.skipped:
            counts[reason] = counts.get(reason, 0) + 1
        return counts


def enumerate_origins(start, end, timezone: str, step_hours: int = 24) -> pd.DatetimeIndex:
    """Local midnights from start to end inclusive; the naive range is localised afterwards so a DST
    day still starts at 00:00 local instead of 24 absolute hours after the previous origin"""
    naive = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=f"{step_hours}h")
    return naive.tz_localize(timezone)


def select_forecast_issue(origin: pd.Timestamp, timezone: str, issue_local_hour: int) -> pd.Timestamp:
    """The forecast issue used for an origin: `issue_local_hour` on the day after the origin's local date,
    which is the run whose leads cover horizon hours 24-71"""
    origin_local_date = pd.Timestamp(origin.tz_convert(timezone).date())
    issue_local = (origin_local_date + pd.Timedelta(days=1, hours=issue_local_hour)).tz_localize(timezone)
    return issue_local.tz_convert("UTC")


def config_feature_lookback(model_config: dict, frequency: pd.Timedelta = HOURLY) -> int:
    """Rows the engineered features of one arm config need in front of its first fit row"""
    names = list(dict.fromkeys(model_config.get("x_features") or []))
    return int(get_required_nan_cutoff(parse_features(names), frequency=frequency)) if names else 0


def grid_feature_lookback(model_configs, frequency: pd.Timedelta = HOURLY) -> int:
    """The grid wide lookback: the longest feature of any arm, so origin admission is arm independent"""
    return max([0] + [config_feature_lookback(config, frequency) for config in model_configs])


def prepare_model_config(model_config: dict, arm_spec: dict, cell: Cell, seed_parameter: str,
                         n_threads: int, device: str | None, window_hours: int | None) -> dict:
    """Seed, thread count and device go into the arm's own parameter names; nothing else is touched"""
    config = copy.deepcopy(model_config)
    params = dict(config.get("model_params") or {})
    if arm_spec.get("stochastic", False):
        params[seed_parameter] = int(cell.seed)
    for name in THREAD_PARAMETERS:
        if name in params:
            params[name] = int(n_threads)
    if device is not None and "device" in params:
        params["device"] = device
    config["model_params"] = params
    config["train_window_size"] = int(window_hours) if window_hours is not None else "all"
    return config


def probe_registry(model_config: dict) -> None:
    """Builds the model once to check that its `model_type` is registered.

    Raises:
        ArmNotInRegistry: the model type is unknown to `build_model_from_config`.
    """
    try:
        build_model_from_config(model_config)
    except ValueError as error:
        if "not recognized" in str(error):
            raise ArmNotInRegistry(str(error)) from error
        raise


def build_cell_context(cell: Cell, spec: dict, model_config: dict, hourly: pd.DataFrame, weather: pd.DataFrame,
                       forecast_frames: dict | None, start, end, n_threads: int = 1, device: str | None = None,
                       window_level: dict | None = None, feature_lookback_hours: int | None = None,
                       windows_override: list[str] | None = None,
                       training_weather: pd.DataFrame | None = None) -> CellContext:
    """Prepares a cell for `run_cell`: arm config, modelling frame, origins and every origin-independent mask.

    Origin admission (null analysis weather in the horizon or the feature lookback, outage hours,
    forecast gap days) is decided here and in `build_origin_inputs` on the unspliced frame, with the
    grid-wide feature lookback, so it does not depend on the arm or the tier.

    Args:
        cell: the cell (community, target, arm, tier, window, normalisation, seed).
        spec: the parsed grid spec (`grid.load_grid_spec`).
        model_config: the arm's model config as read from its YAML; seed, threads, device and training
            window are set on a copy (`prepare_model_config`).
        hourly: hourly community frame of `data_loading.load_community_hourly` (`time` UTC, `consumption`,
            `generation`, `reporting_count`).
        weather: analysis weather of `data_loading.load_analysis_weather` (`time` UTC plus the weather
            columns).
        forecast_frames: forecast tier as `{issue_time (UTC): frame indexed by UTC valid time}`, or None
            when the tier is not built (then the forecast gap rule is not applied, and only an analysis
            cell can run).
        start, end: first and last origin day, local dates in the grid's time zone, both inclusive.
        n_threads: CPU thread count written into the arm's thread parameter.
        device: device override for arms whose config has a `device` parameter; None keeps the config.
        window_level: resolved training-window level; None resolves `cell.window` from the spec.
        feature_lookback_hours: grid-wide feature lookback in hours; None takes the spec's
            `feature_lookback_hours`, else the arm's own.
        windows_override: window levels that replace the spec's when resolving `cell.window`.
        training_weather: MOS arms only: forecast-tier weather for the history rows, indexed by UTC time,
            with the weather columns and the issue column (`training_weather.TRAINING_ISSUE_COLUMN`).

    Returns:
        The `CellContext` of the cell.

    Raises:
        ValueError: the arm config targets another column, the grid lookback is shorter than the arm's own,
            or a training weather series is passed to an arm that does not declare `training_weather`.
        ArmNotInRegistry: the arm's model type is unknown.
        ArmCannotHonourCell: a MOS arm without its training weather series.
        FileNotFoundError: a forecast-tier cell without forecast frames.
    """
    arm_spec = spec["arms"][cell.arm]
    declared_training_weather = arm_training_weather(spec, cell.arm)
    if declared_training_weather is None and training_weather is not None:
        raise ValueError(f"{cell.cell_id}: a training weather series was passed to an arm that does not "
                         f"declare 'training_weather'")
    timezone = spec["timezone"]
    target_column = TARGET_COLUMNS[cell.target]
    weather_columns = list(spec["weather_columns"])
    gap_columns = forecast_gap_columns(spec)
    horizon_hours = int(spec["horizon_hours"])
    splice_from = int(spec["forecast_splice_from_lead_hour"])
    issue_local_hour = int(spec.get("forecast_issue_local_hour", 3))
    level = window_level or window_level_for(spec, cell.window, windows_override)
    hours = level_hours(level, cell.target)

    model_config = prepare_model_config(
        model_config, arm_spec, cell, spec.get("seed_parameter", "random_state"),
                                        n_threads, device, hours)
    if model_config.get("target_feature") != target_column:
        raise ValueError(f"{cell.cell_id}: arm config targets '{model_config.get('target_feature')}', "
                         f"cell targets '{target_column}'")
    probe_registry(model_config)

    frame = build_modelling_frame(hourly, weather, timezone)
    time_index = pd.DatetimeIndex(frame["time_utc"])
    x_feature_names = list(dict.fromkeys(model_config["x_features"]))
    parsed_features = parse_features(x_feature_names)
    arm_cutoff = int(get_required_nan_cutoff(parsed_features, frequency=HOURLY)) if x_feature_names else 0
    lookback = int(feature_lookback_hours if feature_lookback_hours is not None
                   else spec.get("feature_lookback_hours", arm_cutoff))
    if lookback < arm_cutoff:
        raise ValueError(f"{cell.cell_id}: grid feature lookback {lookback} h is shorter than the arm's own "
                         f"{arm_cutoff} h; raise 'feature_lookback_hours' in the grid spec")
    outage = outage_hours(frame["reporting_count"], **spec["outage"]).to_numpy()
    origins = enumerate_origins(start, end, timezone, int(spec["origin_step_hours"]))
    # admission on the analysis frame before any splice, with the grid-wide lookback: arm and tier independent
    nulls = null_weather_origins(origins, time_index, null_weather_hours(frame, weather_columns),
                                 horizon_hours, lookback)
    minimum_dates = [date for date in (level.get("min_origin_date"), arm_min_origin_date(spec, cell.arm)) if date]
    minimum_origin = (max(pd.Timestamp(date).tz_localize(timezone) for date in minimum_dates)
                      if minimum_dates else None)

    def issue_for_origin(origin):
        return select_forecast_issue(origin, timezone, issue_local_hour)

    def spliced_times_for_origin(origin):
        position = time_index.get_indexer([origin.tz_convert("UTC")])[0]
        if position < 0 or position + horizon_hours > len(time_index):
            return None
        return time_index[position + splice_from:position + horizon_hours]

    if forecast_frames is not None:
        require_forecast_columns(forecast_frames, gap_columns, f"{cell.cell_id}: the forecast gap rule")
        if cell.tier != ANALYSIS_TIER:
            require_forecast_columns(forecast_frames, weather_columns, f"{cell.cell_id}: the {cell.tier} splice")
        gaps = forecast_gap_origins(origins, forecast_frames, issue_for_origin, spliced_times_for_origin,
                                    gap_columns)
        gap_rule_applied = True
    else:
        gaps, gap_rule_applied = set(), False
        LOGGER.warning("%s: forecast tier not available, the forecast gap rule is NOT applied to this cell",
                       cell.cell_id)
    if cell.tier != ANALYSIS_TIER and forecast_frames is None:
        raise FileNotFoundError(f"{cell.cell_id}: tier '{cell.tier}' has no forecast frames")

    training_values = training_issue = training_lead_day = None
    if declared_training_weather is not None:
        if training_weather is None:
            raise ArmCannotHonourCell(f"{cell.cell_id}: the arm declares training_weather "
                                      f"{declared_training_weather} but no series was supplied")
        training_lead_day = declared_training_weather["lead_day"]
        aligned = training_weather.reindex(time_index)
        training_values = {column: aligned[column].to_numpy(dtype=float) for column in weather_columns}
        training_issue = (pd.DatetimeIndex(aligned[TRAINING_ISSUE_COLUMN]).tz_convert("UTC").tz_localize(None)
                          .to_numpy(dtype="datetime64[ns]"))

    return CellContext(
        cell=cell, arm_spec=arm_spec, model_config=model_config, target_column=target_column, frame=frame,
        time_index=time_index, parsed_features=parsed_features, arm_nan_cutoff=arm_cutoff,
        feature_lookback_hours=lookback, x_feature_names=x_feature_names, weather_columns=weather_columns,
        horizon_hours=horizon_hours, splice_from_lead_hour=splice_from, window_level=level, window_hours=hours,
        timezone=timezone, origins=origins, outage=outage, null_weather_origins=nulls,
        minimum_origin=minimum_origin, forecast_frames=forecast_frames,
        forecast_issue_local_hour=issue_local_hour, forecast_gap_origins=gaps,
        forecast_gap_rule_applied=gap_rule_applied, n_threads=n_threads,
        training_weather_values=training_values, training_weather_issue=training_issue,
        training_weather_lead_day=training_lead_day,
    )


def splice_forecast_weather(window: pd.DataFrame, horizon_hours: int, forecast_frame: pd.DataFrame,
                            weather_columns: list[str], splice_from_lead_hour: int) -> pd.DataFrame | None:
    """Replaces the weather of horizon hours >= `splice_from_lead_hour` with the forecast; hours before
    keep the analysis. None when the forecast misses one of the spliced timestamps."""
    window = window.reset_index(drop=True).copy()
    horizon_start = len(window) - horizon_hours
    # lead hours splice_from_lead_hour..horizon_hours-1 (24..71 in the grids) take the forecast weather
    spliced_rows = window.index[horizon_start + splice_from_lead_hour:]
    spliced_times = pd.DatetimeIndex(window.loc[spliced_rows, "time_utc"])
    if not spliced_times.isin(forecast_frame.index).all():
        return None
    for column in weather_columns:
        window.loc[spliced_rows, column] = forecast_frame.loc[spliced_times, column].to_numpy()
    return window


def apply_training_weather(window: pd.DataFrame, context: CellContext, history_start: int, position: int,
                           origin: pd.Timestamp) -> pd.DataFrame:
    """MOS arms: the weather of every history row (lookback and fit rows, `history_start` up to the
    origin) becomes the forecast-tier series of the arm's lead day; the horizon rows stay as spliced.

    A history hour without a value cannot be a data gap (the first admissible origin is derived from
    the gap-free part of the series), it means the arm's `min_origin_date` is wrong, so the cell
    stops instead of recording failed origins. The leakage rule is enforced for every origin.
    """
    rows = slice(history_start, position)
    n_history = position - history_start
    window = window.copy()
    for column in context.weather_columns:
        values = context.training_weather_values[column][rows]
        if not np.isfinite(values).all():
            first_missing = context.time_index[rows][~np.isfinite(values)][0]
            raise ArmCannotHonourCell(
                f"{context.cell.cell_id}: no lead day {context.training_weather_lead_day} '{column}' value "
                f"at {first_missing} for the history of origin {origin}; the arm's min_origin_date is "
                f"earlier than its training weather reaches")
        window.loc[window.index[:n_history], column] = values
    issue = select_forecast_issue(origin, context.timezone, context.forecast_issue_local_hour)
    assert_causal(context.training_weather_issue[rows], issue, context.timezone)
    return window


def apply_perturbation(window: pd.DataFrame, horizon_hours: int, target_column: str, weather_columns: list[str],
                       perturbation: str | None, rng: np.random.Generator | None) -> pd.DataFrame:
    """Leakage probes of `invariants.check_leakage_by_substitution`: noise into the horizon target, or a
    shuffle of the horizon weather"""
    if perturbation is None:
        return window
    window = window.copy()
    rng = rng or np.random.default_rng(0)
    horizon_rows = window.index[-horizon_hours:]
    if perturbation == PERTURB_HISTORY_NOISE:
        # the positive control: the arm must react to its own history, otherwise the probe below
        # proves nothing about whether it reacts to the horizon
        history_rows = window.index[:-horizon_hours][-HISTORY_NOISE_HOURS:]
        scale = float(np.nanstd(window.loc[history_rows, target_column].to_numpy())) or 1.0
        window.loc[history_rows, target_column] = rng.normal(0.0, 10.0 * scale, size=len(history_rows))
    elif perturbation == PERTURB_TARGET_NOISE:
        scale = float(np.nanstd(window[target_column].to_numpy())) or 1.0
        window.loc[horizon_rows, target_column] = rng.normal(0.0, scale, size=horizon_hours)
    elif perturbation == PERTURB_WEATHER_SHUFFLE:
        permutation = rng.permutation(horizon_hours)
        for column in weather_columns:
            window.loc[horizon_rows, column] = window.loc[horizon_rows, column].to_numpy()[permutation]
    else:
        raise ValueError(f"unknown perturbation '{perturbation}'")
    return window


NORMALISATION_COLUMNS = {NORMALISATION_PER_METER: "reporting_count"}


def issue_time_denominator(context: CellContext, position: int) -> float:
    """Median of the community's reporting meter count (`reporting_count`) over the 168 h before the origin
    (the last of them 23:00 local on the day before the origin, known at issue time); NaN when the history
    holds no usable positive value, which `run_cell` records as a failed origin.

    It is a constant of the origin, known at issue time; the target is divided by it for fitting and the
    prediction multiplied back, so nothing downstream sees normalised kWh.
    """
    column = NORMALISATION_COLUMNS[context.cell.normalisation]
    if column not in context.frame.columns:
        raise ValueError(f"{context.cell.cell_id}: normalisation '{context.cell.normalisation}' needs "
                         f"the column '{column}', which this community's frame does not carry")
    counts = context.frame[column].to_numpy()[max(0, position - DENOMINATOR_WINDOW_HOURS):position]
    median = float(np.nanmedian(counts)) if len(counts) else float("nan")
    if not np.isfinite(median) or median <= 0:
        LOGGER.warning("%s: no usable meter count median before %s, the origin is recorded failed",
                       context.cell.cell_id, context.time_index[position])
        return float("nan")
    return median


def build_origin_inputs(context: CellContext, origin: pd.Timestamp, perturbation: str | None = None,
                        rng: np.random.Generator | None = None) -> tuple[OriginInputs | None, str | None]:
    """Fit rows, prediction input and truth for one origin, or the reason the origin is skipped.

    Every skip reason below is a property of the community, the target and the training window, except
    `before_window_min_origin_date` when the arm sets its own `min_origin_date`, and `null_climatology_source`
    (climatology arm only); scoring restricts each contrast to the origins all of its cells produced.
    """
    position = context.time_index.get_indexer([origin.tz_convert("UTC")])[0]
    if position < 0:
        return None, SKIP_ORIGIN_NOT_IN_DATA
    horizon_end = position + context.horizon_hours
    if horizon_end > len(context.frame):
        return None, SKIP_HORIZON_BEYOND_DATA
    if context.minimum_origin is not None and origin < context.minimum_origin:
        return None, SKIP_BEFORE_MIN_ORIGIN

    lookback = context.feature_lookback_hours
    if context.window_hours is None:
        history_start = 0
        fit_start = min(lookback, position)
    else:
        history_start = position - context.window_hours - lookback
        if history_start < 0:
            return None, SKIP_INSUFFICIENT_HISTORY
        fit_start = lookback
    observed = np.isfinite(context.frame[context.target_column].to_numpy()[history_start + fit_start:position])
    if observed.sum() < MINIMUM_TRAINING_ROWS:
        return None, SKIP_TOO_FEW_TRAINING_ROWS

    target_values = context.frame[context.target_column].to_numpy()
    truth = target_values[position:horizon_end]
    if np.isnan(truth).any():
        return None, SKIP_NULL_TRUTH
    source_start = position - SEASONAL_SOURCE_LAG_HOURS
    if source_start >= 0 and np.isnan(target_values[source_start:source_start + context.horizon_hours]).any():
        return None, SKIP_NULL_SEASONAL_SOURCE
    if context.model_config.get("model_type") == CLIMATOLOGY_MODEL_TYPE and climatology_source_has_gap(
            context, position, horizon_end):
        return None, SKIP_NULL_CLIMATOLOGY_SOURCE
    if horizon_contains_outage(context.outage, position, context.horizon_hours):
        return None, SKIP_OUTAGE
    if origin in context.null_weather_origins:
        return None, SKIP_NULL_WEATHER
    if origin in context.forecast_gap_origins:
        return None, SKIP_FORECAST_GAP

    window = context.frame.iloc[history_start:horizon_end].reset_index(drop=True)
    if context.cell.tier != ANALYSIS_TIER:
        issue = select_forecast_issue(origin, context.timezone, context.forecast_issue_local_hour)
        forecast_frame = context.forecast_frames.get(issue)
        if forecast_frame is None:
            return None, SKIP_FORECAST_GAP
        window = splice_forecast_weather(window, context.horizon_hours, forecast_frame, context.weather_columns,
                                         context.splice_from_lead_hour)
        if window is None:
            return None, SKIP_FORECAST_GAP
    if context.training_weather_values is not None:
        window = apply_training_weather(window, context, history_start, position, origin)
    window = apply_perturbation(window, context.horizon_hours, context.target_column, context.weather_columns,
                                perturbation, rng)

    denominator = 1.0
    if context.cell.normalisation in NORMALISATION_COLUMNS:
        denominator = issue_time_denominator(context, position)
        if np.isfinite(denominator):
            window[context.target_column] = window[context.target_column] / denominator

    engineered = pd.concat(
        [window, apply_feature_engineering(window.copy(), context.parsed_features, frequency=HOURLY)], axis=1)
    x_all = engineered[context.x_feature_names]
    n_history = len(window) - context.horizon_hours
    x_history = x_all.iloc[:n_history]
    y_history = engineered[[context.target_column]].iloc[:n_history]

    numeric_features = [name for name in context.x_feature_names if name != "time"]
    usable = (x_history.index >= fit_start) & y_history[context.target_column].notna().to_numpy()
    if numeric_features:
        usable &= x_history[numeric_features].notna().all(axis=1).to_numpy()

    x_test = set_test_values_to_nan(x_all.iloc[n_history:], [context.target_column])
    prediction_input = pd.concat([pd.concat([x_history, y_history], axis=1).reset_index(drop=True), x_test],
                                 ignore_index=True)
    # Two views of the same window. Row-independent learners cannot train on a null target, so they
    # get the filtered rows. Arms that cut the window by position would misalign on a dropped row,
    # so they get every hour from `fit_start` on and mask the gaps themselves.
    in_window = x_history.index >= fit_start
    # The timestamps of the fit rows, carried explicitly: `x_fit` has no `time` column in any tree or
    # ridge config, so a consumer cannot derive them.
    window_times = pd.DatetimeIndex(context.time_index[history_start:history_start + n_history])
    return OriginInputs(
        origin=origin,
        x_fit=x_history[usable].reset_index(drop=True),
        y_fit=y_history[usable].reset_index(drop=True),
        x_fit_window=x_history[in_window].reset_index(drop=True),
        y_fit_window=y_history[in_window].reset_index(drop=True),
        fit_times=window_times[usable],
        fit_window_times=window_times[in_window],
        prediction_input=prediction_input,
        horizon_times_utc=context.time_index[position:horizon_end],
        truth=truth,
        denominator=denominator,
    ), None


def measure_model_size(model) -> int | None:
    """Trees for the boosters, coefficients for the linear arms, parameters for the networks, None otherwise"""
    inner = getattr(model, "model", None)
    if inner is not None:
        if hasattr(inner, "get_booster"):
            return int(inner.get_booster().num_boosted_rounds())
        if hasattr(inner, "tree_count_"):
            return int(inner.tree_count_)
        if hasattr(inner, "n_estimators_"):
            return int(inner.n_estimators_)
        if hasattr(inner, "estimators_"):
            return int(len(inner.estimators_))
        if hasattr(inner, "coef_"):
            return int(np.size(inner.coef_)) + 1
        if hasattr(inner, "params"):
            return int(np.size(inner.params))
    for attribute in ("network", "pipeline", "model"):
        candidate = getattr(model, attribute, None)
        if candidate is not None and hasattr(candidate, "parameters"):
            try:
                return int(sum(parameter.numel() for parameter in candidate.parameters()))
            except TypeError:
                continue
    return None


def climatology_source_has_gap(context: CellContext, position: int, horizon_end: int) -> bool:
    """True when the climatology arm would return NaN for a horizon hour, judged with the model's own
    profile function on the history rows before the origin"""
    params = context.model_config.get("model_params") or {}
    window_days = int(params.get("window_days", DEFAULT_WINDOW_DAYS))
    timezone = str(params.get("timezone", LOCAL_TIMEZONE))
    first = max(0, position - (window_days + CLIMATOLOGY_LOOKBACK_MARGIN_DAYS) * 24)
    profile, _ = profile_for_origin(
        pd.DatetimeIndex(context.time_index[first:position]), context.frame[context.target_column].to_numpy()[first:position],
        context.time_index[position], window_days, timezone)
    step_hours = pd.DatetimeIndex(context.time_index[position:horizon_end]).tz_convert(timezone).hour.to_numpy()
    return not np.isfinite(profile[step_hours]).all()


def fit_arm(context: CellContext, inputs: OriginInputs) -> tuple:
    """Builds a fresh model from the cell's config and fits it on the fit view the arm declares.

    Returns:
        The fitted model and the number of fit rows.
    """
    model = build_model_from_config(context.model_config)
    model.data_frequency = HOURLY
    x, y, times = fit_frame_for(model, inputs)
    model.fit(x, y)
    return model, len(x)


def fit_frame_for(model, inputs: OriginInputs) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """The fit frame the arm declared it needs, with the timestamps of its rows"""
    if getattr(model, "requires_contiguous_fit_frame", False):
        return inputs.x_fit_window, inputs.y_fit_window, inputs.fit_window_times
    return inputs.x_fit, inputs.y_fit, inputs.fit_times


def predict_arm(model, context: CellContext, inputs: OriginInputs) -> np.ndarray:
    """Predicts the horizon of one origin.

    Returns:
        `horizon_hours` predictions in the (possibly normalised) target unit; `prediction_rows` multiplies
        the denominator back.

    Raises:
        ValueError: the arm returned the wrong number of values or a non-finite value, which the caller
            treats as a failed attempt.
    """
    prediction = model.predict(context.horizon_hours, inputs.prediction_input)
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    if len(prediction) != context.horizon_hours:
        raise ValueError(f"{context.cell.cell_id}: arm returned {len(prediction)} values for "
                         f"{context.horizon_hours} horizon hours")
    if not np.isfinite(prediction).all():
        raise ValueError(f"{context.cell.cell_id}: arm returned {int((~np.isfinite(prediction)).sum())} "
                         f"non-finite values for {context.horizon_hours} horizon hours")
    return prediction


def training_progress(model) -> dict | None:
    """Epochs of the fit a torch arm has just run, read off the wrapper; None for arms without an epoch loop.

    Read only: nothing here touches the network, the optimizer or a random generator, so recording it
    cannot change a prediction. `best_validation_epoch`, `nonfinite_validation_epochs` and
    `stopped_by_patience` are set by the LSTM only and are None for the other nets"""
    trained = getattr(model, "number_of_trained_epochs", None)
    if not isinstance(trained, int):
        return None
    return dict(trained_epochs=trained,
                max_epochs=getattr(model, "max_epochs", None),
                early_stopping_patience=getattr(model, "early_stopping_patience", None),
                best_validation_epoch=getattr(model, "best_validation_epoch", None),
                nonfinite_validation_epochs=getattr(model, "number_of_nonfinite_validation_epochs", None),
                stopped_by_patience=getattr(model, "stopped_by_patience", None))


def describe_training_progress(fits: list[dict]) -> dict:
    """Cost-record keys for the epochs of every fit of a cell, in origin order; empty for arms without
    an epoch loop, so tree and foundation cells keep their record unchanged.

    A fit counts as ended at the cap when it ran `max_epochs` epochs without the patience rule firing;
    that is the under-training symptom a short window can produce"""
    if not fits:
        return {}
    caps = sorted({fit["max_epochs"] for fit in fits if fit["max_epochs"] is not None})
    patiences = sorted({fit["early_stopping_patience"] for fit in fits if fit["early_stopping_patience"] is not None})
    nonfinite = [fit["nonfinite_validation_epochs"] for fit in fits if fit["nonfinite_validation_epochs"] is not None]
    at_cap = [fit for fit in fits if fit["max_epochs"] is not None and fit["trained_epochs"] >= fit["max_epochs"]
              and fit["stopped_by_patience"] is not True]
    return dict(
        trained_epochs_per_fit=[fit["trained_epochs"] for fit in fits],
        best_validation_epoch_per_fit=[fit["best_validation_epoch"] for fit in fits],
        max_epochs=caps[0] if len(caps) == 1 else caps,
        early_stopping_patience=patiences[0] if len(patiences) == 1 else patiences,
        n_fits_at_epoch_cap=len(at_cap),
        n_nonfinite_validation_epochs=int(sum(nonfinite)) if nonfinite else None,
        n_fits_with_nonfinite_validation=sum(1 for value in nonfinite if value > 0) if nonfinite else None,
    )


def fit_and_predict(context: CellContext, inputs: OriginInputs, model=None) -> tuple:
    """One attempt; `model` is reused when the arm's refit policy says so. Returns model, prediction
    and the cost of this attempt (seconds)"""
    fit_seconds = 0.0
    n_rows = 0
    if model is None:
        started = time.perf_counter()
        model, n_rows = fit_arm(context, inputs)
        fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    prediction = predict_arm(model, context, inputs)
    return model, prediction, fit_seconds, time.perf_counter() - started, n_rows


def device_type(device) -> str:
    """`cuda:0`, `torch.device("cuda", 0)` and `"cuda"` are all `"cuda"`"""
    return str(device).split(":")[0]


def xgboost_booster_device(inner) -> str | None:
    """The device the fitted booster really uses, from its own config; XGBoost switches a cuda request
    to cpu inside the C++ core when no GPU is visible and only warns"""
    if not hasattr(inner, "get_booster"):
        return None
    try:
        config = json.loads(inner.get_booster().save_config())
        return device_type(config["learner"]["generic_param"]["device"])
    except (AttributeError, KeyError, ValueError) as error:
        LOGGER.warning("booster device not readable (%s: %s), using the configured device",
                       type(error).__name__, error)
        return None


def lightgbm_booster_device(inner) -> str | None:
    """The device the fitted LightGBM booster was trained with (`device_type`, alias `device`; the
    library default is cpu); None for anything that is not a fitted LGBM estimator"""
    if not hasattr(inner, "booster_"):
        return None
    try:
        params = inner.booster_.params
        return device_type(str(params.get("device_type", params.get("device", "cpu"))).lower())
    except Exception as error:
        LOGGER.warning("lightgbm device not readable (%s: %s), using the configured device",
                       type(error).__name__, error)
        return None


def catboost_device(inner) -> str | None:
    """The device of the fitted CatBoost model from its own parameters (`task_type` CPU or GPU, GPU
    being cuda); None for anything that is not a fitted CatBoost estimator"""
    if not hasattr(inner, "get_all_params"):
        return None
    try:
        task_type = str(inner.get_all_params()["task_type"]).lower()
    except Exception as error:
        LOGGER.warning("catboost device not readable (%s: %s), using the configured device",
                       type(error).__name__, error)
        return None
    return "cuda" if task_type == "gpu" else task_type


def measured_device(model, configured: str) -> str:
    """The device type a fitted model runs on: the first parameter of a torch module (under
    `.network`, `.model`, `._model` or the wrapper itself), else the wrapper's own `.device`, else the
    device read off the fitted XGBoost booster, LightGBM booster or CatBoost model, else the configured
    one (an unfitted model, or an arm that reports nothing)"""
    import torch

    for candidate in (getattr(model, "network", None), getattr(model, "model", None),
                      getattr(model, "_model", None), model):
        if isinstance(candidate, torch.nn.Module):
            first_parameter = next(candidate.parameters(), None)
            if first_parameter is not None:
                return device_type(first_parameter.device)
    wrapper_device = getattr(model, "device", None)
    if isinstance(wrapper_device, (torch.device, str)):
        return device_type(wrapper_device)
    inner = getattr(model, "model", None)
    for read_device in (xgboost_booster_device, lightgbm_booster_device, catboost_device):
        fitted_device = read_device(inner)
        if fitted_device is not None:
            return fitted_device
    return device_type(configured)


def model_provenance(model, context: "CellContext") -> tuple[str, str]:
    """The device and the model class that ACTUALLY ran, read off the fitted model.

    The configured device is a request, not a fact: the torch wrappers, Chronos and XGBoost switch to
    cpu on their own when no GPU is visible. A model of None (an origin recorded failed) therefore
    reads as the configured device and "failed"; any fitted model reads as the device it was measured
    on.
    """
    configured = str(context.model_config["model_params"].get("device", "cpu"))
    if model is None:
        return configured, FAILED_MODEL_CLASS
    declared_class = getattr(model, "model_class_label", None)
    model_class = declared_class if isinstance(declared_class, str) else type(model).__name__
    return measured_device(model, configured), model_class


def prediction_rows(context: CellContext, inputs: OriginInputs, prediction: np.ndarray,
                    failed: bool = False, device: str = "", model_class: str = "",
                    retried: bool = False) -> pd.DataFrame:
    """The stored rows of one origin, one per lead hour, in the columns of `persistence.PREDICTION_COLUMNS`.

    `origin` and `time` are UTC; the prediction is multiplied back by the origin's denominator, so it is
    in kWh for every normalisation. A failed origin carries its NaN prediction and `failed=True`.
    """
    cell = context.cell
    return pd.DataFrame({
        "origin": inputs.origin.tz_convert("UTC"),
        "time": inputs.horizon_times_utc,
        "lead_hour": np.arange(context.horizon_hours),
        "arm": cell.arm, "tier": cell.tier, "window": cell.window, "normalisation": cell.normalisation,
        "seed": cell.seed, "community_id": cell.community_id, "target": cell.target,
        "prediction": prediction * inputs.denominator, "truth": inputs.truth, "failed": bool(failed),
        "device": device, "model_class": model_class, "retried": bool(retried),
    })


def refit_every_origins_of(arm_spec: dict, arm: str, refit: str) -> int | None:
    """The k of an `every_k` arm (origins, a count >= 1), None for any other policy.

    Raises ValueError for a missing, non-integer (bool included) or < 1 k under `every_k`, and for
    `refit_every_origins` given under another policy; checked before the first origin."""
    declared = arm_spec.get(REFIT_EVERY_K_KEY)
    if refit != REFIT_EVERY_K:
        if declared is not None:
            raise ValueError(f"arm {arm}: {REFIT_EVERY_K_KEY} is only valid with refit: {REFIT_EVERY_K}, "
                             f"not refit: {refit}")
        return None
    if isinstance(declared, bool) or not isinstance(declared, int) or declared < 1:
        raise ValueError(f"arm {arm}: refit: {REFIT_EVERY_K} needs {REFIT_EVERY_K_KEY} as an integer >= 1, "
                         f"got {declared!r}")
    return declared


def fit_is_due(calendar_position: int, last_fit_slot: int | None, k: int) -> bool:
    """Whether an `every_k` arm fits at this origin. `calendar_position` is the index in `context.origins`
    (scored and skipped origins alike); due positions are 0, k, 2k, ...; `last_fit_slot` is the
    `position // k` of the slot the held model was fitted for (None: no model). A due position that was
    skipped leaves its slot unfitted, so the next scored origin of that slot fits."""
    return last_fit_slot is None or calendar_position // k > last_fit_slot


def run_cell(context: CellContext, log_every: int = 25) -> CellResult:
    """Every origin of the cell; the arm is refitted per origin or fitted once, as its refit policy
    says, and an origin whose fit or prediction raises twice is recorded failed with a NaN prediction."""
    refit = context.arm_spec.get("refit", REFIT_PER_ORIGIN)
    refit_every_origins = refit_every_origins_of(context.arm_spec, context.cell.arm, refit)
    held_model, last_fit_slot, fit_origins = None, None, []
    model = None
    last_fitted_model = None
    frames, skipped = [], []
    fit_seconds = predict_seconds = failed_attempt_seconds = 0.0
    n_fits = n_retries = n_failed = n_fit_rows = 0
    effective_context = None
    n_not_converged = 0
    fit_progress = []
    for index, origin in enumerate(context.origins):
        inputs, reason = build_origin_inputs(context, origin)
        if reason is not None:
            skipped.append((origin, reason))
            continue
        if refit == REFIT_EVERY_K:
            due = fit_is_due(index, last_fit_slot if held_model is not None else None, refit_every_origins)
            reusable = None if due else held_model
        else:
            reusable = model if refit == REFIT_NONE else None
        fits_before = n_fits
        failed = retried = False
        if not np.isfinite(inputs.denominator):
            # no usable meter count: failed origin with a NaN prediction, no substitute value
            model, failed, n_failed = None, True, n_failed + 1
            fitted = predicted = 0.0
            rows = 0
            prediction = np.full(context.horizon_hours, np.nan)
        else:
            attempt_started = time.perf_counter()
            try:
                model, prediction, fitted, predicted, rows = fit_and_predict(context, inputs, reusable)
                n_fits += int(reusable is None)
            except (ArmCannotHonourCell, TrainingWeatherLeak):
                raise
            except Exception as error:  # noqa: BLE001 - the policy is: retry once, then record failed
                failed_attempt_seconds += time.perf_counter() - attempt_started
                LOGGER.warning("%s: origin %s raised %s: %s, retrying once", context.cell.cell_id, origin,
                               type(error).__name__, error)
                n_retries += 1
                retried = True
                attempt_started = time.perf_counter()
                try:
                    model, prediction, fitted, predicted, rows = fit_and_predict(context, inputs, None)
                    n_fits += 1
                except (ArmCannotHonourCell, TrainingWeatherLeak):
                    raise
                except Exception as retry_error:  # noqa: BLE001
                    failed_attempt_seconds += time.perf_counter() - attempt_started
                    LOGGER.error("%s: origin %s failed twice (%s: %s), recorded without a prediction",
                                 context.cell.cell_id, origin, type(retry_error).__name__, retry_error)
                    # second failure: stored with a NaN prediction and failed=True, no substitute value
                    model, failed, n_failed = None, True, n_failed + 1
                    fitted = predicted = 0.0
                    rows = 0
                    prediction = np.full(context.horizon_hours, np.nan)
        if refit == REFIT_EVERY_K:
            if model is not None:
                held_model = model
                if n_fits > fits_before:
                    last_fit_slot = index // refit_every_origins
                    fit_origins.append(origin.isoformat())
            elif failed and np.isfinite(inputs.denominator):
                held_model = None
        if model is not None:
            last_fitted_model = model
            if n_fits > fits_before:
                progress = training_progress(model)
                if progress is not None:
                    fit_progress.append(progress)
        fit_seconds += fitted
        predict_seconds += predicted
        n_fit_rows = rows or n_fit_rows
        if getattr(model, "latest_converged", True) is False:
            n_not_converged += 1
        effective_context = (getattr(model, "effective_context_length", None)
                             or getattr(model, "effective_sequence_length", None) or effective_context)
        device, model_class = model_provenance(model, context)
        frames.append(prediction_rows(context, inputs, prediction, failed, device, model_class, retried))
        if (index + 1) % log_every == 0:
            LOGGER.info("%s: %d/%d origins, %d scored", context.cell.cell_id, index + 1, len(context.origins),
                        len(frames))

    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    cost = dict(
        fit_seconds=round(fit_seconds, 3),
        predict_seconds=round(predict_seconds, 3),
        failed_attempt_seconds=round(failed_attempt_seconds, 3),
        device=model_provenance(last_fitted_model, context)[0],
        n_threads=int(context.n_threads),
        n_params_or_estimators=(measure_model_size(last_fitted_model)
                                if last_fitted_model is not None else None),
        # the shortened encoder is the handicap the window imposes, so the cell carries the context
        # length the arm actually used, not the one the config asked for
        effective_context_length=effective_context,
        n_fits_not_converged=n_not_converged,
        n_trials=0,
        n_fits=n_fits,
        n_fit_rows=int(n_fit_rows),
        n_origins_scored=len(frames),
        n_origins_total=len(context.origins),
        n_retries=n_retries,
        n_failed_origins=n_failed,
        refit=refit,
        refit_every_origins=refit_every_origins,
        normalisation=context.cell.normalisation,
        window_length=context.window_level["lengths"].get(context.cell.target,
                                                          context.window_level["lengths"].get("*")),
        feature_lookback_hours=int(context.feature_lookback_hours),
        forecast_gap_rule_applied=context.forecast_gap_rule_applied,
        **describe_training_progress(fit_progress),
    )
    if refit == REFIT_EVERY_K:
        cost["fit_origins"] = fit_origins
    if context.training_weather_lead_day is not None:
        cost["training_weather"] = f"forecast_tier lead_day {context.training_weather_lead_day}"
    LOGGER.info("%s: %d/%d origins scored, %d fits, %d failed, fit %.1fs predict %.1fs, skipped %s",
                context.cell.cell_id, len(frames), len(context.origins), n_fits, n_failed, fit_seconds,
                predict_seconds, CellResult(predictions, cost, skipped, len(context.origins)).skipped_counts())
    return CellResult(predictions, cost, skipped, len(context.origins))
