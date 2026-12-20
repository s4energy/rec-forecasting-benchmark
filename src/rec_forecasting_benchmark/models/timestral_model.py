"""Zero shot forecasting with Mistral's Timestral time series foundation model.

Like Chronos-2 and TiRex-2 the model is pretrained, so `fit` performs no training and the forecast
comes entirely from the context handed to `predict`. Weather is passed as known future covariates
`(1, C, T + H)`, the same information the other foundation arms receive; the timestamp column is not
a covariate.

The package is installed in a separate virtual environment (optional dependency group `timestral` in
`pyproject.toml`) that uses the same torch as the other arms.

Two settings align the arm with chronos2 and tirex2, both read off `timestral/forecaster.py` (1.0.0):
- `forecast` defaults to `symmetric_averaging=True` (a sign flip test time augmentation) and
  `clip_nonnegative=True` (clamp at 0 when the context is non-negative). The other foundation arms run
  without their sign flip augmentation and no arm is clipped, so both are configurable, and every
  Timestral config of the benchmark switches them off.
- Missing values: Chronos-2 takes NaN natively, the TiRex wrapper fills them with the context mean.
  `fill_missing: native` passes NaN on (Timestral masks them), `fill_missing: mean` applies exactly
  the TiRex fill, so each foundation arm can be given a Timestral counterpart with the same treatment.
"""

import logging

import numpy as np
import pandas as pd
import torch
from rec_forecasting_benchmark.models.BaseModel import BaseModel
from rec_forecasting_benchmark.models.tirex_model import TiRexModel

LOGGER = logging.getLogger("models.timestral")

DEFAULT_MODEL_NAME = "mistralai/Timestral-209M"
DEFAULT_CONTEXT_LENGTH = 2048
DEFAULT_DEVICE = "cpu"
DEFAULT_TIME_COLUMN = "time"
DEFAULT_QUANTILE_LEVEL = 0.5
FILL_NATIVE = "native"
FILL_MEAN = "mean"

_FORECASTER_CACHE: dict[tuple[str, str, str | None], object] = {}


def get_cached_forecaster(model_name: str, device: str, revision: str | None = None):
    """Loads a Timestral forecaster once per (model, device, revision) and reuses it afterwards"""
    cache_key = (model_name, device, revision)
    if cache_key not in _FORECASTER_CACHE:
        from timestral import TimestralForecaster

        _FORECASTER_CACHE[cache_key] = TimestralForecaster.from_pretrained(model_name, device=device,
                                                                            revision=revision)
    return _FORECASTER_CACHE[cache_key]


class TimestralModel(BaseModel):
    """BaseModel wrapper around a pretrained Timestral forecaster"""

    def __init__(self, features: list[str], target: str, params: dict):
        super().__init__(features, target)
        params = dict(params or {})

        self.model_name = str(params.get("model_name", DEFAULT_MODEL_NAME))
        # hub commit of the checkpoint; None loads the hub's main ref
        self.revision = params.get("revision")
        self.context_length = int(params.get("context_length", DEFAULT_CONTEXT_LENGTH))
        requested_device = str(params.get("device", DEFAULT_DEVICE))
        self.device = (
            requested_device
            if requested_device != "cuda" or torch.cuda.is_available()
            else "cpu"
        )
        if self.device != requested_device:
            LOGGER.warning("timestral: cuda requested but no GPU is visible, running on cpu; the cell's "
                           "device column records cpu")
        self.time_column = str(params.get("time_column", DEFAULT_TIME_COLUMN))
        self.use_covariates = bool(params.get("use_covariates", True))
        self.symmetric_averaging = bool(params.get("symmetric_averaging", False))
        self.clip_nonnegative = bool(params.get("clip_nonnegative", False))
        self.fill_missing = str(params.get("fill_missing", FILL_NATIVE))
        if self.fill_missing not in (FILL_NATIVE, FILL_MEAN):
            raise ValueError(f"fill_missing must be '{FILL_NATIVE}' or '{FILL_MEAN}', got '{self.fill_missing}'")
        self.quantile_level = float(params.get("quantile_level", DEFAULT_QUANTILE_LEVEL))
        self.random_state = params.get("random_state")

        self.covariate_columns = [
            feature for feature in features if feature != self.time_column
        ]
        self.model: torch.nn.Module | None = None
        self.latest_train_row_count: int | None = None

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """No training happens, the model is used zero shot"""
        self.latest_train_row_count = len(x)

    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Forecasts the configured quantile of the horizon zero shot from the last `context_length` history rows.

        Runs on the configured device (`cpu` when `cuda` is requested but not visible, with a warning).

        Args:
            steps: horizon length in hourly rows.
            x: history rows followed by the `steps` horizon rows. The target of the context rows is the input series;
                with `use_covariates`, each configured column except `time_column` is a known covariate over context and
                horizon, shape `(1, covariates, context + steps)`. Missing values follow `fill_missing`.

        Returns:
            Array of shape `(steps,)`.
        """
        history_frame = x[:-steps]
        future_frame = x[-steps:]

        self.latest_y_train = history_frame[self.target]
        self.latest_x_train = history_frame[self.features]

        context_frame = history_frame.iloc[-self.context_length :]
        target_values = self._prepare(context_frame[self.target].to_numpy(dtype=float))

        known_covariates = None
        if self.use_covariates and self.covariate_columns:
            covariate_series = []
            for column in self.covariate_columns:
                past_values = pd.to_numeric(context_frame[column], errors="coerce").to_numpy(dtype=float)
                future_values = pd.to_numeric(future_frame[column], errors="coerce").to_numpy(dtype=float)
                covariate_series.append(self._prepare(np.concatenate([past_values, future_values])))
            known_covariates = np.vstack(covariate_series)[None, :, :]

        forecaster = get_cached_forecaster(self.model_name, self.device, self.revision)
        self.model = forecaster.model
        if self.random_state is not None:
            torch.manual_seed(int(self.random_state))
        forecast = forecaster.forecast(
            target_values[None, None, :],
            prediction_length=steps,
            known_covariates=known_covariates,
            symmetric_averaging=self.symmetric_averaging,
            clip_nonnegative=self.clip_nonnegative,
        )

        quantile_forecast = forecast.quantile(self.quantile_level)
        self.latest_prediction = quantile_forecast[0, 0, :steps].detach().cpu().numpy().astype(float)
        return self.latest_prediction

    def plot_interpretability(self) -> dict:
        """A pretrained model exposes no feature importances; returns an empty dict"""
        return {}

    def _prepare(self, values: np.ndarray) -> np.ndarray:
        if self.fill_missing == FILL_MEAN:
            return TiRexModel._fill_missing(values)
        return values
