"""Base class of every arm, the recursive tabular arm `TreeModel` and its XGBoost, LightGBM and CatBoost classes."""

from abc import ABC, abstractmethod
from typing import Any, Optional
import numpy as np
import pandas as pd
import xgboost as xgb
from rec_forecasting_benchmark.modeling import predict_timeinterval

from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

HOURLY_STEP = pd.Timedelta(hours=1)


def assert_contiguous_hourly_grid(frame: pd.DataFrame, time_column: str, arm_name: str):
    """Direct arms cut the frame into seasons and windows by position, so a dropped row
    would silently misalign them. Missing values are handled inside the arm; the caller
    must pass the unfiltered window. No time column means the check cannot run."""
    if time_column not in frame.columns:
        return
    steps = pd.to_datetime(frame[time_column]).diff().iloc[1:]
    gaps = steps[steps != HOURLY_STEP]
    if len(gaps):
        first_gap_position = int(gaps.index[0])
        raise ValueError(
            f"{arm_name} needs a contiguous hourly frame, found {len(gaps)} step(s) that "
            f"are not 1 h, the first of {gaps.iloc[0]} before row {first_gap_position}. "
            f"Pass the unfiltered window, the arm handles missing values itself."
        )


def train_validation_split(n_samples: int, validation_fraction: float, embargo: int) -> tuple[slice, slice]:
    """Sample slices for early stopping, with an embargo between the two blocks.

    The sequence arms build their samples with a stride of one hour, so the horizon of the last
    training window overlaps the horizon of the first validation windows. Without a gap the
    stopping criterion is chosen partly on targets the epoch already fitted, and by an amount that
    differs between arms because their window counts differ. `embargo` is the prediction length:
    it is taken out of the training block, so the validation block keeps its size.
    """
    n_validation = int(n_samples * validation_fraction)
    if n_validation <= 0:
        return slice(0, n_samples), slice(n_samples, n_samples)
    n_train = max(0, n_samples - n_validation - int(embargo))
    return slice(0, n_train), slice(n_samples - n_validation, n_samples)


class BaseModel(ABC):
    """Interface of an arm: `fit` on the training window, then `predict` the last rows of a history-plus-horizon frame."""

    # Arms that cut the fit frame by position (sequence models, state space models) need every
    # hour of the window, gaps included, and mask missing values themselves. Row-independent
    # learners get the filtered frame instead, because they cannot train on a null target.
    requires_contiguous_fit_frame: bool = False

    # Most arms read the target history out of the frame handed to `predict`, so perturbing that
    # frame is enough to prove the arm reacts to its own history. A state-space arm does not:
    # statsmodels' `forecast` conditions on the sample the model was *fitted* on and ignores the
    # history in the prediction frame entirely. Such an arm declares False, and the leakage
    # probe's positive control refits it on the perturbed window instead of only re-predicting.
    conditions_on_prediction_history: bool = True

    def __init__(self, features: list[str], target: str):
        self.features: list[str] = features
        self.target: str = target
        self.latest_prediction: Optional[np.ndarray] = None
        self.latest_y_train: Optional[np.ndarray] = None
        self.latest_x_train: Optional[np.ndarray] = None
        # sampling step of the data, set by the caller that knows the data; None reads feature
        # name durations as row counts
        self.data_frequency: Optional[str] = None

    @abstractmethod
    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """Fits the arm on the training window.

        Args:
            x: training rows, one per hour, with the configured feature columns (a `time` column, in UTC, only if
                the config lists it). Every hour of the window if `requires_contiguous_fit_frame`, else only the
                rows with a finite target and finite features.
            y: the same rows, column `self.target`.
        """

    @abstractmethod
    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Predicts the last `steps` rows of `x`; the rows before them are the history.

        Args:
            steps: horizon length in hourly rows (72 in the benchmark).
            x: history rows followed by the `steps` horizon rows, hourly, with a RangeIndex. The horizon rows
                carry no target (NaN), and their target-derived features are blanked.

        Returns:
            Array of shape `(steps,)`, one prediction per horizon hour, also kept in `latest_prediction`.
        """

    def get_latest_predictions(self) -> dict[str, np.ndarray]:
        """Returns `{target: latest prediction}`; raises RuntimeError before the first `predict`."""
        if self.latest_prediction is None:
            raise RuntimeError(
                "No self.latest_prediction available. Call `self.predict` first."
            )

        return {self.target: self.latest_prediction}

    def plot_interpretability(self) -> dict[str, Any]:
        """Returns interpretability figures by name; empty for this arm."""
        return {}


class TreeModel(BaseModel, ABC):
    """Tabular arm that predicts the horizon row by row, feeding each prediction back into its lag features."""

    def __init__(self, features: list[str], target: str, params: dict):
        super().__init__(features, target)
        self.model : any = None
        self.params : dict = params
        self.latest_prediction_steps : int= None

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """Fits the regressor on `x[self.features]` and `y[self.target]`."""
        self.model.fit(x[self.features], y[self.target])

    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Predicts the last `steps` rows of `x` recursively (`modeling.predict_timeinterval`).

        Args:
            steps: horizon length in hourly rows.
            x: history rows followed by the horizon rows; must hold `self.features` and `self.target`. Lag and
                rolling-mean features of the horizon rows are recomputed from the predictions.

        Returns:
            Array of shape `(steps,)`.
        """
        self.latest_prediction_steps = steps
        self.latest_y_train = x[:-steps][self.target]
        self.latest_x_train = x[:-steps][self.features]

        self.latest_prediction, self.latest_filled_x_test = predict_timeinterval(
            self.model,
            x[-steps:][self.features],
            x[:-steps][self.features],
            x[:-steps][[col for col in x.columns if col not in self.features]],
            self.target,
            frequency=self.data_frequency,
        )

        return self.latest_prediction


class XGBoostModel(TreeModel):
    """Recursive tabular arm on the XGBoost `XGBRegressor`, built from the config's `model_params`."""

    def __init__(self, features: list[str], target: str, params: dict):
        super().__init__(features, target, params)
        self.model = xgb.XGBRegressor(**params)


class LightGBMModel(TreeModel):
    """Recursive tabular arm on the LightGBM `LGBMRegressor`, built from the config's `model_params`."""

    def __init__(self, features: list[str], target: str, params: dict):
        super().__init__(features, target, params)
        self.model = LGBMRegressor(**params)


class CatBoostModel(TreeModel):
    """Recursive tabular arm on the CatBoost `CatBoostRegressor`, built from the config's `model_params`."""

    def __init__(self, features: list[str], target: str, params: dict):
        super().__init__(features, target, params)
        self.model = CatBoostRegressor(**params)
