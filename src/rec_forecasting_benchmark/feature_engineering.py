"""Lag, rolling-mean and calendar features, parsed from the feature names of an arm config"""

import re

import numpy as np
import pandas as pd

DURATION_UNIT_TO_TIMEDELTA = {
    "min": pd.Timedelta(minutes=1),
    "h": pd.Timedelta(hours=1),
}

DATETIME_FEATURES = [
    "hour",
    "hour_sin",
    "hour_cos",
    "weekday",
    "weekday_sin",
    "weekday_cos",
]


def get_steps_for_duration(
    value: int, unit: str | None, frequency: pd.Timedelta | str | None
) -> int:
    """Converts a feature suffix into a number of rows.

    A feature without a unit, or a call without a known frequency, reads the number as a row
    count; at an hourly sampling step hours and rows are the same thing.
    """
    if unit is None or frequency is None:
        return int(value)

    frequency = pd.Timedelta(frequency)
    steps = (DURATION_UNIT_TO_TIMEDELTA[unit] * int(value)) / frequency
    if steps != int(steps):
        raise ValueError(
            f"duration {value}{unit} is not a whole multiple of the sampling step {frequency}"
        )
    return int(steps)


def get_rolling_mean_features(
    df: pd.DataFrame, features: list[str], window_sizes: list[int]
) -> pd.DataFrame:
    """Rolling mean over the previous `window` rows (current row excluded) with a full window required"""
    result = pd.DataFrame(index=df.index)
    for feature in features:
        for window in window_sizes:
            rolling_obj = df[feature].shift(1).rolling(window=window, min_periods=window)
            result[f"{feature}_mean_{window}"] = rolling_obj.mean()
    return result


def get_lag_features(
    df: pd.DataFrame, columns: list[str], lags: list[int]
) -> pd.DataFrame:
    """Shifts every column by every lag, in rows"""
    result = pd.DataFrame(index=df.index)
    for col in columns:
        for lag in lags:
            result[f"{col}_lag_{lag}h"] = df[col].shift(lag)
    return result


def get_datetime_features(time_series: pd.Series, columns: list[str]) -> pd.DataFrame:
    """Calendar features: hour, hour_sin, hour_cos, weekday, weekday_sin, weekday_cos.

    The features read the clock of `time_series` as given; the benchmark frame passes local Europe/Vienna time
    (storage stays UTC).
    """
    time_series = pd.to_datetime(time_series)
    features = pd.DataFrame(index=time_series.index)

    if "hour" in columns:
        features["hour"] = time_series.dt.hour

    if ("hour_sin" in columns) or ("hour_cos" in columns):
        # elapsed hours since local midnight, not the clock hour: on DST days they differ (0..24 on the fall-back day)
        hours_elapsed = (
            (time_series - time_series.dt.normalize()) / pd.Timedelta("1 hour")
        ).astype(int)
        features["hour_sin"] = np.sin(2 * np.pi * hours_elapsed / 24)
        features["hour_cos"] = np.cos(2 * np.pi * hours_elapsed / 24)

    if ("weekday_sin" in columns) or ("weekday_cos" in columns):
        weekday_elapsed = time_series.dt.weekday.astype(int)
        features["weekday_sin"] = np.sin(2 * np.pi * weekday_elapsed / 7)
        features["weekday_cos"] = np.cos(2 * np.pi * weekday_elapsed / 7)

    if "weekday" in columns:
        features["weekday"] = time_series.dt.weekday

    return features


def parse_features(x_features: list[str]) -> list[dict]:
    """Extracts instructions for 'apply_feature_engineering' on how to engineer a feature based on its name.

    Recognised: `<base>_mean_<n>[min|h]` (rolling mean), `<base>_lag_<n>(min|h)`, and the calendar
    features of `get_datetime_features`. Every other name is a base column.
    """
    result = []

    for feature in x_features:
        roll_match = re.match(r"^(.*?)_(mean)_(\d+)(min|h)?$", feature)
        if roll_match:
            base, func, window, unit = roll_match.groups()
            result.append(
                {
                    "type": "roll",
                    "base": base,
                    "function": func,
                    "window": int(window),
                    "window_unit": unit,
                    "name": feature,
                }
            )
            continue

        lag_match = re.match(r"^(.*?)_lag_(\d+)(min|h)$", feature)
        if lag_match:
            base, lag, unit = lag_match.groups()
            result.append(
                {
                    "type": "lag",
                    "base": base,
                    "lag": int(lag),
                    "lag_unit": unit,
                    "name": feature,
                }
            )
            continue

        if feature in DATETIME_FEATURES:
            result.append({"type": "datetime", "feature": feature})
            continue

        result.append({"type": "base", "feature": feature})

    return result


def apply_feature_engineering(
    df: pd.DataFrame,
    feature_config: list[dict],
    time_col: str = "time",
    frequency: pd.Timedelta | str | None = None,
) -> pd.DataFrame:
    """Applies the lag, rolling-mean and calendar steps of `feature_config` to `df`.

    Args:
        df: input rows in time order, with the base columns and `time_col`.
        feature_config: output of `parse_features`.
        time_col: timestamp column for the calendar features (local time in the benchmark frame).
        frequency: sampling step that turns durations such as '24h' into rows; None reads them as row
            counts.

    Returns:
        Only the newly created lag, rolling-mean and calendar columns, on the index of `df`.
    """
    result = df.copy()
    new_featues = set()

    lag_features = [feature for feature in feature_config if feature["type"] == "lag"]
    if lag_features:
        for feat in lag_features:
            base_feature = feat["base"]
            lags = [get_steps_for_duration(feat["lag"], feat.get("lag_unit"), frequency)]
            result_lag = get_lag_features(result[[base_feature]], [base_feature], lags)
            # the column is named after the configured feature, not after the converted step
            # count, because the pipeline selects its features by the configured name
            result_lag.columns = [feat.get("name", result_lag.columns[0])]
            result = pd.concat(
                [result.drop(columns=result_lag.columns, errors="ignore"), result_lag],
                axis=1,
            )
            new_featues.update(result_lag.columns)

    roll_features = [feature for feature in feature_config if feature["type"] == "roll"]
    if roll_features:
        for feat in roll_features:
            base_feature = feat["base"]
            window_size = get_steps_for_duration(
                feat["window"], feat.get("window_unit"), frequency
            )
            result_rolling = get_rolling_mean_features(
                result[[base_feature]], [base_feature], [window_size]
            )
            result_rolling.columns = [feat.get("name", result_rolling.columns[0])]
            result = pd.concat(
                [
                    result.drop(columns=result_rolling.columns, errors="ignore"),
                    result_rolling,
                ],
                axis=1,
            )
            new_featues.update(result_rolling.columns)

    datetime_features = [
        feature for feature in feature_config if feature["type"] == "datetime"
    ]
    if datetime_features:
        datetime_columns = [feat["feature"] for feat in datetime_features]
        result_datetime = get_datetime_features(
            result[time_col], columns=datetime_columns
        )
        result = pd.concat(
            [
                result.drop(columns=result_datetime.columns, errors="ignore"),
                result_datetime,
            ],
            axis=1,
        )
        new_featues.update(result_datetime.columns)

    if len(new_featues) == 1:  # to avoid returning a pd.Series
        return pd.DataFrame(result[list(new_featues)])
    else:
        return result[list(new_featues)]


def get_required_nan_cutoff(
    parsed_features: list[dict], frequency: pd.Timedelta | str | None = None
) -> int:
    """Leading rows that become NaN through lags and rolling windows, as a row count.

    Durations carrying a unit are converted with the sampling step; a 24h lag on quarter hourly
    data consumes 96 rows.
    """
    unit_field = {"lag": "lag_unit", "window": "window_unit"}
    nan_cutoffs = [0]

    for act_parse_feature in parsed_features:
        for act_field in unit_field:
            value = act_parse_feature.get(act_field)
            if value is None:
                continue
            nan_cutoffs.append(
                get_steps_for_duration(
                    value, act_parse_feature.get(unit_field[act_field]), frequency
                )
            )

    return max(nan_cutoffs)
