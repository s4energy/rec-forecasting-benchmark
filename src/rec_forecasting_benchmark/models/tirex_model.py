"""Zero shot forecasting with the TiRex-2 time series foundation model.

Like Chronos-2 the model is pretrained, so `fit` performs no training and the forecast comes
entirely from the context handed to `predict`.

TiRex-2 conditions on known future covariates, which it expects as one series spanning the
context and the forecast horizon. Every configured covariate known for the horizon is passed that way
(`x_features`; the benchmark passes weather only, no calendar features); nothing is read from the
target inside the horizon.

Device note: the configs run the model on cpu, which selects the pure PyTorch kernels. The cuda path builds
Triton and C++ kernels through `mlstm_kernels` and `flashrnn`, which failed with the torch of the paper's runs
(2.7.0+cu128) and was not tried with the pinned torch 2.8.0 (`docs/computational_environment.md`, Compatibility
note).
"""

import logging

import numpy as np
import pandas as pd
import torch
from rec_forecasting_benchmark.models.BaseModel import BaseModel

LOGGER = logging.getLogger("models.tirex")

DEFAULT_MODEL_NAME = "NX-AI/TiRex-2"
DEFAULT_CONTEXT_LENGTH = 2048
DEFAULT_DEVICE = "cpu"
DEFAULT_QUANTILE_INDEX = 4
DEFAULT_TIME_COLUMN = "time"

_MODEL_CACHE: dict[tuple[str, str], object] = {}


class _NoGpuTritonDriver:
    """Placeholder Triton driver for processes that see no GPU.

    Loading TiRex-2 imports the Triton kernels of `mlstm_kernels`, whose `@triton.autotune`
    decorators ask Triton for the active GPU driver at import time. In a process that sees no GPU,
    Triton finds zero drivers and the import raises. The cpu device never launches those kernels; if
    one is launched anyway, this driver raises instead of computing.
    """

    def get_benchmarker(self):
        """Returns a benchmarker that raises RuntimeError when called."""
        def refuse(*args, **kwargs):
            raise RuntimeError("Triton kernel launched although no GPU is visible")

        return refuse


def load_model_without_gpu(model_name: str):
    """Loads TiRex-2 for the cpu when no GPU is visible, without Triton's driver lookup failing.

    The kernel modules are imported inside `load_model` (the mlstm backend registry), not by
    `import tirex2`, so the placeholder driver has to be active for the whole load.
    """
    from tirex2 import load_model
    from triton.runtime import driver

    driver.set_active(_NoGpuTritonDriver())
    try:
        return load_model(model_name, device="cpu")
    finally:
        driver.reset_active()


def get_cached_model(model_name: str, device: str):
    """Loads a TiRex model once per (model, device) and reuses it afterwards"""
    cache_key = (model_name, device)
    if cache_key not in _MODEL_CACHE:
        if device == "cpu" and not torch.cuda.is_available():
            _MODEL_CACHE[cache_key] = load_model_without_gpu(model_name)
        else:
            from tirex2 import load_model

            _MODEL_CACHE[cache_key] = load_model(model_name, device=device)
    return _MODEL_CACHE[cache_key]


class TiRexModel(BaseModel):
    """BaseModel wrapper around a pretrained TiRex-2 model"""

    def __init__(self, features: list[str], target: str, params: dict):
        super().__init__(features, target)
        params = dict(params or {})

        self.model_name = str(params.get("model_name", DEFAULT_MODEL_NAME))
        self.context_length = int(params.get("context_length", DEFAULT_CONTEXT_LENGTH))
        requested_device = str(params.get("device", DEFAULT_DEVICE))
        self.device = (
            requested_device
            if requested_device != "cuda" or torch.cuda.is_available()
            else "cpu"
        )
        if self.device != requested_device:
            LOGGER.warning("tirex2: cuda requested but no GPU is visible, running on cpu; the cell's "
                           "device column records cpu")
        self.time_column = str(params.get("time_column", DEFAULT_TIME_COLUMN))
        self.use_covariates = bool(params.get("use_covariates", True))
        self.sign_flip_augmentation = bool(params.get("sign_flip_augmentation", False))
        self.quantile_index = int(params.get("quantile_index", DEFAULT_QUANTILE_INDEX))
        self.random_state = params.get("random_state")

        self.covariate_columns = [
            feature for feature in features if feature != self.time_column
        ]
        self.latest_train_row_count: int | None = None

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """No training happens, the model is used zero shot"""
        self.latest_train_row_count = len(x)

    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Forecasts quantile `quantile_index` of the horizon zero shot from the last `context_length` history rows.

        Missing values of the target context and of each covariate series are filled with the series' finite mean
        (0 when none is finite). Runs on the configured device (`cpu` when `cuda` is requested but not visible).

        Args:
            steps: horizon length in hourly rows.
            x: history rows followed by the `steps` horizon rows. With `use_covariates`, each configured column except
                `time_column` is passed as one future covariate series spanning context and horizon, shape
                `(covariates, context + steps)`.

        Returns:
            Array of shape `(steps,)`.
        """
        from tirex2 import TimeseriesType

        history_frame = x[:-steps]
        future_frame = x[-steps:]

        self.latest_y_train = history_frame[self.target]
        self.latest_x_train = history_frame[self.features]

        context_frame = history_frame.iloc[-self.context_length :]
        target_values = context_frame[self.target].to_numpy(dtype=float)
        target_tensor = torch.tensor(
            self._fill_missing(target_values)[None, :], dtype=torch.float32
        )

        future_covariates = None
        if self.use_covariates and self.covariate_columns:
            covariate_series = []
            for column in self.covariate_columns:
                past_values = pd.to_numeric(
                    context_frame[column], errors="coerce"
                ).to_numpy(dtype=float)
                future_values = pd.to_numeric(
                    future_frame[column], errors="coerce"
                ).to_numpy(dtype=float)
                covariate_series.append(
                    self._fill_missing(np.concatenate([past_values, future_values]))
                )
            future_covariates = torch.tensor(
                np.vstack(covariate_series), dtype=torch.float32
            )

        model = get_cached_model(self.model_name, self.device)
        if self.random_state is not None:
            torch.manual_seed(int(self.random_state))
        forecast_kwargs = (
            {"tta_sign_flip": True} if self.sign_flip_augmentation else {}
        )
        forecast = model.forecast(
            [
                TimeseriesType(
                    target=target_tensor,
                    past_covariates=None,
                    future_covariates=future_covariates,
                )
            ],
            prediction_length=steps,
            output_type="numpy",
            **forecast_kwargs,
        )

        quantile_forecast = np.asarray(forecast[0])
        self.latest_prediction = quantile_forecast[0, self.quantile_index, :steps].astype(float)
        return self.latest_prediction

    def plot_interpretability(self) -> dict:
        """A pretrained model exposes no feature importances; returns an empty dict"""
        return {}

    @staticmethod
    def _fill_missing(values: np.ndarray) -> np.ndarray:
        if np.isfinite(values).all():
            return values
        finite_mean = np.nanmean(values[np.isfinite(values)]) if np.isfinite(values).any() else 0.0
        return np.where(np.isfinite(values), values, finite_mean)
