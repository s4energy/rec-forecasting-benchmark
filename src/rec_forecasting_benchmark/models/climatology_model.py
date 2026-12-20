"""Seven day climatology reference: the mean of each local clock hour over the last 7 complete local days.

For an origin with local date O (00:00 Europe/Vienna, the history frame handed to `predict` ends there)
the profile value of local hour h is the mean of the hourly target at local hour h over the days
O-7 ... O-1. The same profile forecasts every horizon step (lead hours 0-71): the local hour of a step
selects the profile value. For the lead days 2 and 3 of an issue at 03:00 on day D = O+1 this is the
mean over the days D-8 ... D-2. Only rows of the history frame are read, nothing at or after the origin.

No substitute values: when one of the days on which local hour h exists has no finite value for it
(NaN or no row), the profile of h is NaN and so is every horizon step with local hour h. Fewer days
are never averaged over a real gap, no other lag is substituted. The benchmark runner does not send
such an origin through the fit failure path: `cell_runner` skips it before the fit
(`null_climatology_source`, this arm only, using `profile_for_origin` below), and the NaN the model
would return stays as a last guard.

Daylight saving convention (stored timestamps are UTC, local hour and day bounds are Europe/Vienna):
- fall-back day: local hour 02 occurs twice; the finite values among the two are averaged first, then
  enter the 7 day mean as one value. One missing repeat leaves the other observed value of that local hour
  on that day. Both repeats missing keeps the day NaN, and every other hour stays strict.
- spring-forward day: local hour 02 does not exist on the clock. That is a calendar fact, not a missing
  observation: the profile of hour 02 is the mean over the days on which it exists
  (6 of 7 for the 7 origins whose window contains the day). A real NaN of an existing hour stays strict.
- a target day that itself lacks hour 02 simply has no horizon step with that hour; a target day with the
  hour twice gives both steps the same profile value.

No covariates, no fitting, no randomness, cpu only. The timestamps are read from the `time` column, which
the configured `x_features` must contain, as for the foundation model wrappers. `latest_days_used` records
per horizon step how many of the 7 days had a finite value.
"""

import numpy as np
import pandas as pd
from rec_forecasting_benchmark.models.BaseModel import BaseModel

LOCAL_TIMEZONE = "Europe/Vienna"
DEFAULT_WINDOW_DAYS = 7
DEFAULT_TIME_COLUMN = "time"
DEVICE = "cpu"
# random_state is accepted so that one seeded config convention covers every arm; the
# forecast does not depend on it
KNOWN_PARAMS = {"window_days", "time_column", "timezone", "device", "random_state"}


def hour_exists_on_clock(local_date: pd.Timestamp, hour: int, timezone: str) -> bool:
    """False only for the hour a spring-forward day skips"""
    shifted = (local_date + pd.Timedelta(hours=hour)).tz_localize(timezone, ambiguous=True, nonexistent="shift_forward")
    return shifted.hour == hour


def profile_for_origin(history_times: pd.DatetimeIndex, history_values: np.ndarray, origin: pd.Timestamp,
                       window_days: int = DEFAULT_WINDOW_DAYS, timezone: str = LOCAL_TIMEZONE) -> tuple:
    """Profile per local clock hour (24 values, NaN where a day with that hour has no finite value) and the
    number of days with a finite value; only rows before `origin` are read. A repeated hour (fall-back day)
    is the mean of its finite repeats, NaN only when no repeat is finite; a single hour is its own value."""
    before_origin = history_times < origin
    history_local = history_times[before_origin].tz_convert(timezone)
    frame = pd.DataFrame({"date": history_local.normalize().tz_localize(None), "hour": history_local.hour,
                          "value": np.asarray(history_values, dtype=float)[before_origin]})
    # fall-back day: the two repeats of local hour 02 collapse to the mean of their finite values
    per_day_hour = frame.groupby(["date", "hour"])["value"].agg(lambda group: group.mean(skipna=True)).to_dict()
    origin_date = origin.tz_convert(timezone).normalize().tz_localize(None)
    window_dates = [origin_date - pd.Timedelta(days=offset) for offset in range(window_days, 0, -1)]
    profile = np.full(24, np.nan)
    days_used = np.zeros(24, dtype=int)
    for hour in range(24):
        # spring-forward day: a skipped local hour is not a missing value, the day is left out for that hour
        existing = [date for date in window_dates if hour_exists_on_clock(date, hour, timezone)]
        day_values = np.array([per_day_hour.get((date, hour), np.nan) for date in existing], dtype=float)
        days_used[hour] = int(np.isfinite(day_values).sum())
        if len(existing) and days_used[hour] == len(existing):
            profile[hour] = day_values.mean()
    return profile, days_used


class ClimatologyModel(BaseModel):
    """Forecasts every horizon step with the strict mean of its local hour over the previous days"""

    def __init__(self, features: list[str], target: str, params: dict | None = None):
        super().__init__(list(features or []), target)
        params = dict(params or {})
        unknown_params = set(params) - KNOWN_PARAMS
        if unknown_params:
            raise ValueError(
                f"unknown model_params for Climatology: {sorted(unknown_params)}, "
                f"known are {sorted(KNOWN_PARAMS)}"
            )
        if str(params.get("device", DEVICE)) != DEVICE:
            raise ValueError("the climatology reference runs on cpu only")

        self.window_days = int(params.get("window_days", DEFAULT_WINDOW_DAYS))
        self.time_column = str(params.get("time_column", DEFAULT_TIME_COLUMN))
        self.timezone = str(params.get("timezone", LOCAL_TIMEZONE))
        if self.window_days < 1:
            raise ValueError(f"window_days must be positive, got {self.window_days}")
        if self.time_column not in self.features:
            raise ValueError(f"x_features must contain the timestamp column '{self.time_column}'")
        self.device = DEVICE
        self.latest_train_row_count: int | None = None
        self.latest_days_used: np.ndarray | None = None

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """No training happens, the forecast is read from the history"""
        self.latest_train_row_count = len(x)

    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Forecasts each horizon hour with the profile value of its Europe/Vienna clock hour.

        Args:
            steps: horizon length in hourly rows.
            x: history rows followed by the `steps` horizon rows, with the target column and the UTC timestamp
                column `time_column`; the first horizon row is the origin.

        Returns:
            Array of shape `(steps,)`; NaN for every step whose local hour has a missing day in the window.
        """
        history_frame = x[:-steps]
        self.latest_y_train = history_frame[self.target]
        self.latest_x_train = history_frame[self.features]

        times = pd.DatetimeIndex(pd.to_datetime(x[self.time_column], utc=True))
        horizon_local = times[-steps:].tz_convert(self.timezone)
        profile, days_used = profile_for_origin(
            times[:-steps], self.latest_y_train.to_numpy(dtype=float), times[-steps], self.window_days, self.timezone)

        step_hours = horizon_local.hour.to_numpy()
        self.latest_days_used = days_used[step_hours]
        self.latest_prediction = profile[step_hours]
        return self.latest_prediction

    def plot_interpretability(self) -> dict:
        """No interpretability output; returns an empty dict"""
        return {}
