"""Seasonal naive forecast: repeat the value observed one season earlier.

The prediction for horizon hour h is the measurement 168 h before that hour, the same hour of
the same weekday one week earlier. When the history is shorter than a week, so the weekly lag lies
before the first row, the daily lag of 24 h is used instead; beyond the first horizon day
that daily lag lands inside the horizon and repeats the value forecast for the day before,
the ordinary m=24 continuation. A missing measurement at the source is forecast as NaN; no
other lag is substituted. `latest_rules` records per horizon hour which rule fired.

No covariates, no fitting, no randomness: this arm is the skill score denominator of the
benchmark. The target history reaches the model through the frame handed to `predict`, in
the same way the foundation model wrappers read it.
"""

import numpy as np
import pandas as pd
from rec_forecasting_benchmark.models.BaseModel import BaseModel

DEFAULT_SEASONAL_PERIOD = 168
DEFAULT_FALLBACK_PERIOD = 24
RULE_SEASONAL = "seasonal"
RULE_FALLBACK = "fallback"
RULE_MISSING_SOURCE = "missing_source"
# random_state is accepted so that one seeded config convention covers every arm; the
# forecast does not depend on it
KNOWN_PARAMS = {"seasonal_period", "fallback_period", "random_state"}


class SeasonalNaiveModel(BaseModel):
    """Repeats the observation one seasonal period before every horizon step"""

    def __init__(self, features: list[str], target: str, params: dict | None = None):
        super().__init__(list(features or []), target)
        params = dict(params or {})
        unknown_params = set(params) - KNOWN_PARAMS
        if unknown_params:
            raise ValueError(
                f"unknown model_params for SeasonalNaive: {sorted(unknown_params)}, "
                f"known are {sorted(KNOWN_PARAMS)}"
            )

        self.seasonal_period = int(params.get("seasonal_period", DEFAULT_SEASONAL_PERIOD))
        self.fallback_period = int(params.get("fallback_period", DEFAULT_FALLBACK_PERIOD))
        self.latest_train_row_count: int | None = None
        self.latest_used_periods: np.ndarray | None = None
        self.latest_rules: np.ndarray | None = None

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """No training happens, the forecast is read from the history"""
        self.latest_train_row_count = len(x)

    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Repeats, for each horizon hour, the value `seasonal_period` rows earlier (`fallback_period` when that lies
        before the history).

        Args:
            steps: horizon length in hourly rows.
            x: contiguous hourly history rows followed by the `steps` horizon rows; only the target column of the
                history is read.

        Returns:
            Array of shape `(steps,)`; NaN where the source value is missing.

        Raises:
            ValueError: the history is shorter than `fallback_period`.
        """
        history_frame = x[:-steps]
        self.latest_y_train = history_frame[self.target]
        self.latest_x_train = history_frame[self.features]

        history_values = self.latest_y_train.to_numpy(dtype=float)
        if len(history_values) < self.fallback_period:
            raise ValueError(
                f"history of {len(history_values)} rows is shorter than the fallback "
                f"period of {self.fallback_period}"
            )

        extended_series = np.concatenate([history_values, np.full(steps, np.nan)])
        used_periods = np.zeros(steps, dtype=int)
        rules = np.empty(steps, dtype=object)
        history_length = len(history_values)

        for horizon_index in range(steps):
            position = history_length + horizon_index
            source_position = position - self.seasonal_period
            rule = RULE_SEASONAL
            if source_position < 0:
                source_position = position - self.fallback_period
                rule = RULE_FALLBACK
            source_value = extended_series[source_position]
            extended_series[position] = source_value
            used_periods[horizon_index] = position - source_position
            rules[horizon_index] = rule if np.isfinite(source_value) else RULE_MISSING_SOURCE

        self.latest_used_periods = used_periods
        self.latest_rules = rules
        self.latest_prediction = extended_series[history_length:]
        return self.latest_prediction

    def plot_interpretability(self) -> dict:
        """No interpretability output; returns an empty dict"""
        return {}
