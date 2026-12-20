"""Zero shot forecasting with the Chronos-2 time series foundation model.

The model is pretrained and is not fitted on the community series at all. `fit` therefore only
records the size of the training window; the forecast is produced from the context handed to
`predict`. That removes the per split refitting the tree and lstm models need.

Chronos-2 accepts covariates: every column of the context frame besides the target is a past
covariate, and every column also present in the future frame is a known future covariate.
Which covariates the model receives is set by `x_features` in the config; the benchmark passes weather
only (temp, grad), no calendar features, so the inputs differ from the trained models.

The configured `x_features` must contain the timestamp column, because the model needs regular
timestamps to infer the frequency and the seasonal phase. It must not contain target derived
features: the target history reaches the model through the context, and the splitter blanks
those columns inside the horizon anyway.

"""

import numpy as np
import pandas as pd
import torch
from rec_forecasting_benchmark.models.BaseModel import BaseModel

DEFAULT_MODEL_NAME = "amazon/chronos-2"
DEFAULT_CONTEXT_LENGTH = 2048
DEFAULT_DEVICE = "cuda"
DEFAULT_TORCH_DTYPE = "bfloat16"
DEFAULT_QUANTILE_LEVEL = 0.5
DEFAULT_TIME_COLUMN = "time"
DEFAULT_ITEM_ID = "target_series"

# loading the weights takes seconds and the wrapper can be constructed many times in one process, so
# the loaded pipelines are shared process wide
_PIPELINE_CACHE: dict[tuple[str, str, str], object] = {}


def get_cached_pipeline(model_name: str, device: str, torch_dtype: str):
    """Loads a Chronos pipeline once per (model, device, dtype) and reuses it afterwards"""
    cache_key = (model_name, device, torch_dtype)
    if cache_key not in _PIPELINE_CACHE:
        from chronos import BaseChronosPipeline

        _PIPELINE_CACHE[cache_key] = BaseChronosPipeline.from_pretrained(
            model_name,
            device_map=device,
            torch_dtype=getattr(torch, torch_dtype),
        )
    return _PIPELINE_CACHE[cache_key]


class ChronosModel(BaseModel):
    """BaseModel wrapper around a pretrained Chronos pipeline"""

    def __init__(self, features: list[str], target: str, params: dict):
        super().__init__(features, target)
        params = dict(params or {})

        self.model_name = str(params.get("model_name", DEFAULT_MODEL_NAME))
        self.context_length = int(params.get("context_length", DEFAULT_CONTEXT_LENGTH))
        self.torch_dtype = str(params.get("torch_dtype", DEFAULT_TORCH_DTYPE))
        self.quantile_level = float(params.get("quantile_level", DEFAULT_QUANTILE_LEVEL))
        self.time_column = str(params.get("time_column", DEFAULT_TIME_COLUMN))
        self.use_covariates = bool(params.get("use_covariates", True))
        self.flip_equivariance = bool(params.get("flip_equivariance", False))
        # the quantile head is deterministic, the seed only pins any sampling a future
        # pipeline version might introduce
        self.random_state = params.get("random_state")

        requested_device = str(params.get("device", DEFAULT_DEVICE))
        self.device = (
            requested_device
            if requested_device != "cuda" or torch.cuda.is_available()
            else "cpu"
        )

        self.covariate_columns = [
            feature for feature in features if feature != self.time_column
        ]
        self.latest_train_row_count: int | None = None

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """No training happens, the model is used zero shot"""
        self.latest_train_row_count = len(x)

    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Forecasts the configured quantile of the horizon zero shot from the last `context_length` history rows.

        Runs on the configured device (`cpu` when `cuda` is requested but not visible). With `flip_equivariance` the
        prediction is the half difference of the forecasts of the context and of the negated context.

        Args:
            steps: horizon length in hourly rows.
            x: history rows followed by the `steps` horizon rows, with the target and the UTC timestamp column
                `time_column` (passed to Chronos as naive UTC). With `use_covariates`, the other configured columns are
                past covariates on the history rows and known future covariates on the horizon rows.

        Returns:
            Array of shape `(steps,)`.

        Raises:
            ValueError: the forecast has no column for the configured quantile.
        """
        history_frame = x[:-steps]
        future_frame = x[-steps:]

        self.latest_y_train = history_frame[self.target]
        self.latest_x_train = history_frame[self.features]

        context_frame = history_frame.iloc[-self.context_length :]
        prediction = self._predict_from_context(context_frame, future_frame, steps)

        if self.flip_equivariance:
            flipped_context = context_frame.copy()
            flipped_context[self.target] = -flipped_context[self.target]
            flipped_prediction = self._predict_from_context(
                flipped_context, future_frame, steps
            )
            prediction = 0.5 * (prediction - flipped_prediction)

        self.latest_prediction = prediction
        return self.latest_prediction

    def plot_interpretability(self) -> dict:
        """A pretrained model exposes no feature importances; returns an empty dict"""
        return {}

    def _predict_from_context(
        self, context_frame: pd.DataFrame, future_frame: pd.DataFrame, steps: int
    ) -> np.ndarray:
        pipeline = self._get_pipeline()
        if self.random_state is not None:
            torch.manual_seed(int(self.random_state))

        context_df = pd.DataFrame(
            {
                "item_id": DEFAULT_ITEM_ID,
                "timestamp": pd.to_datetime(
                    context_frame[self.time_column], utc=True
                ).dt.tz_localize(None),
                self.target: context_frame[self.target].to_numpy(dtype=float),
            }
        )
        future_df = None

        if self.use_covariates and self.covariate_columns:
            for column in self.covariate_columns:
                context_df[column] = pd.to_numeric(
                    context_frame[column], errors="coerce"
                ).to_numpy(dtype=float)

            future_df = pd.DataFrame(
                {
                    "item_id": DEFAULT_ITEM_ID,
                    "timestamp": pd.to_datetime(
                        future_frame[self.time_column], utc=True
                    ).dt.tz_localize(None),
                }
            )
            for column in self.covariate_columns:
                future_df[column] = pd.to_numeric(
                    future_frame[column], errors="coerce"
                ).to_numpy(dtype=float)

        forecast = pipeline.predict_df(
            context_df,
            future_df=future_df,
            id_column="item_id",
            timestamp_column="timestamp",
            target=self.target,
            prediction_length=steps,
            quantile_levels=[self.quantile_level],
            context_length=self.context_length,
        )

        quantile_column = self._get_quantile_column(forecast)
        return forecast[quantile_column].to_numpy(dtype=float)[:steps]

    def _get_pipeline(self):
        return get_cached_pipeline(self.model_name, self.device, self.torch_dtype)

    def _get_quantile_column(self, forecast: pd.DataFrame) -> str:
        # chronos `predict_df` names each quantile column `str(level)`; its `predictions` column is the
        # median in chronos-forecasting 2.3.1 (`chronos2/pipeline.py:817`, 'the median is returned as
        # the mean here'), never a mean; no other column is substituted for the configured quantile
        quantile_name = str(self.quantile_level)
        if quantile_name not in forecast.columns:
            raise ValueError(
                f"chronos returned no column '{quantile_name}' for the configured quantile "
                f"{self.quantile_level}, only {list(forecast.columns)}"
            )
        return quantile_name
