"""SARIMAX with the weather and calendar features as exogenous regressors.

The model is fitted by maximum likelihood on the training window and forecasts the whole
horizon directly from the state at the origin, conditioned on the exogenous values of the
horizon, which are known (weather analysis or forecast, calendar). It does not consume its
own predictions, so target derived features are rejected: a lag of the target inside the
horizon would either be missing or leak the truth.

Exogenous regressors are mean imputed and standardised with the training statistics, which
keeps the optimiser well conditioned when a radiation column in W/m² sits next to a sine of
the hour. The time column, when configured, is not a regressor: it is used to verify that the
frame is on a contiguous hourly grid, because the seasonal period is counted in rows and a
dropped row would misalign it. Missing target values are handled by the Kalman filter. The fit is
the expensive part of this arm; `maxiter` bounds it, and the wall-clock time of the latest fit is kept in
`latest_fit_seconds`.
"""

import re
import logging
import time
import warnings

import numpy as np
import pandas as pd
from rec_forecasting_benchmark.models.BaseModel import BaseModel, assert_contiguous_hourly_grid
from statsmodels.tsa.statespace.sarimax import SARIMAX

DEFAULT_ORDER = (1, 0, 1)
DEFAULT_SEASONAL_ORDER = (1, 1, 1, 24)
DEFAULT_MAXITER = 50
DEFAULT_METHOD = "lbfgs"
DEFAULT_TREND = "n"
DEFAULT_ENFORCE_STATIONARITY = False
DEFAULT_ENFORCE_INVERTIBILITY = False
DEFAULT_TIME_COLUMN = "time"
LOGGER = logging.getLogger("models.sarimax")
ARM_NAME = "SARIMAX"
SCALING_EPSILON = 1e-8


def parse_order(value, default: tuple) -> tuple[int, ...]:
    """Accepts a yaml list, a tuple or a string such as '(1, 0, 1)'"""
    if value is None:
        return tuple(default)
    if isinstance(value, str):
        value = re.findall(r"\d+", value)
    parsed = tuple(int(item) for item in value)
    if len(parsed) != len(default):
        raise ValueError(f"order {value} must have {len(default)} entries")
    return parsed


class SarimaxModel(BaseModel):
    """BaseModel wrapper around a statsmodels SARIMAX fit"""
    requires_contiguous_fit_frame = True
    conditions_on_prediction_history = False


    def __init__(self, features: list[str], target: str, params: dict | None = None):
        super().__init__(list(features or []), target)
        params = dict(params or {})

        self.order = parse_order(params.get("order"), DEFAULT_ORDER)
        self.seasonal_order = parse_order(
            params.get("seasonal_order"), DEFAULT_SEASONAL_ORDER
        )
        self.maxiter = int(params.get("maxiter", DEFAULT_MAXITER))
        self.method = str(params.get("method", DEFAULT_METHOD))
        self.trend = str(params.get("trend", DEFAULT_TREND))
        self.enforce_stationarity = bool(
            params.get("enforce_stationarity", DEFAULT_ENFORCE_STATIONARITY)
        )
        self.enforce_invertibility = bool(
            params.get("enforce_invertibility", DEFAULT_ENFORCE_INVERTIBILITY)
        )
        self.time_column = str(params.get("time_column", DEFAULT_TIME_COLUMN))
        self.exogenous_columns = [
            feature for feature in self.features if feature != self.time_column
        ]

        target_derived_features = [
            feature for feature in self.features if feature.startswith(f"{target}_")
        ]
        if target_derived_features:
            raise ValueError(
                f"SARIMAX forecasts the horizon directly, target derived exogenous "
                f"features are not allowed: {target_derived_features}"
            )

        self.fitted_model = None
        self.feature_means: np.ndarray | None = None
        self.feature_standard_deviations: np.ndarray | None = None
        self.latest_fit_seconds: float | None = None
        self.latest_fit_row_count: int | None = None

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """Fits SARIMAX by maximum likelihood on the training window and records convergence and fit time.

        Args:
            x: every hour of the training window (contiguous hourly, checked on `time_column` when present), with the
                exogenous columns; missing exogenous values are mean imputed with the training means.
            y: the same rows, column `self.target`; NaN targets are left to the Kalman filter.

        Raises:
            ValueError: the frame is not contiguous hourly, or an exogenous column is not numeric.
        """
        fit_start_time = time.perf_counter()
        assert_contiguous_hourly_grid(x, self.time_column, ARM_NAME)

        exogenous = self._get_scaled_exogenous(x, fit_scaling=True)
        endogenous = y[self.target].to_numpy(dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                endogenous,
                exog=exogenous,
                order=self.order,
                seasonal_order=self.seasonal_order,
                trend=self.trend,
                enforce_stationarity=self.enforce_stationarity,
                enforce_invertibility=self.enforce_invertibility,
            )
            self.fitted_model = model.fit(
                disp=False, maxiter=self.maxiter, method=self.method
            )

        # the warning filter above hides every convergence and stationarity message, so the one
        # fact that matters is read off the result instead: a non-converged MLE still forecasts,
        # and the benchmark has to be able to say how often that happened
        retvals = getattr(self.fitted_model, "mle_retvals", None) or {}
        self.latest_converged = bool(retvals.get("converged", True))
        self.latest_iterations = int(retvals.get("iterations", retvals.get("nit", 0)) or 0)
        if not self.latest_converged:
            LOGGER.warning("%s: MLE did not converge in %d iterations of maxiter %d",
                           ARM_NAME, self.latest_iterations, self.maxiter)
        self.latest_fit_row_count = len(endogenous)
        self.latest_fit_seconds = time.perf_counter() - fit_start_time

    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Forecasts `steps` hours after the end of the fitted sample from the exogenous values of the horizon rows.

        Args:
            steps: horizon length in hourly rows.
            x: contiguous hourly history rows followed by the `steps` horizon rows. Only the exogenous columns of the
                horizon rows enter the forecast; the history in `x` is not read (see
                `conditions_on_prediction_history`).

        Returns:
            Array of shape `(steps,)`.

        Raises:
            RuntimeError: `fit` was not called.
        """
        if self.fitted_model is None:
            raise RuntimeError("no fitted model available, call `fit` first")

        assert_contiguous_hourly_grid(x, self.time_column, ARM_NAME)
        history_frame = x[:-steps]
        future_frame = x[-steps:]

        self.latest_y_train = history_frame[self.target]
        self.latest_x_train = history_frame[self.features]

        future_exogenous = self._get_scaled_exogenous(future_frame)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = self.fitted_model.forecast(steps=steps, exog=future_exogenous)

        self.latest_prediction = np.asarray(forecast, dtype=float)[:steps]
        return self.latest_prediction

    def plot_interpretability(self) -> dict:
        """No interpretability output; returns an empty dict"""
        return {}

    def _get_scaled_exogenous(
        self, frame: pd.DataFrame, fit_scaling: bool = False
    ) -> np.ndarray | None:
        if not self.exogenous_columns:
            return None

        exogenous_frame = frame[self.exogenous_columns]
        non_numeric_columns = [
            column
            for column in self.exogenous_columns
            if pd.api.types.is_datetime64_any_dtype(exogenous_frame[column])
            or pd.api.types.is_timedelta64_dtype(exogenous_frame[column])
            or pd.api.types.is_string_dtype(exogenous_frame[column])
        ]
        if non_numeric_columns:
            raise ValueError(
                f"SARIMAX regressors must be numeric, got {non_numeric_columns}; a "
                f"timestamp would be coerced into an epoch regressor"
            )
        feature_matrix = exogenous_frame.apply(pd.to_numeric).to_numpy(dtype=float)

        if fit_scaling:
            self.feature_means = np.nan_to_num(np.nanmean(feature_matrix, axis=0))
            standard_deviations = np.nanstd(feature_matrix, axis=0)
            self.feature_standard_deviations = np.where(
                np.isfinite(standard_deviations) & (standard_deviations > SCALING_EPSILON),
                standard_deviations,
                1.0,
            )

        filled_matrix = np.where(
            np.isfinite(feature_matrix), feature_matrix, self.feature_means
        )
        return (filled_matrix - self.feature_means) / self.feature_standard_deviations
