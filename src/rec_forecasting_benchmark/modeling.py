"""Recursive multi-step prediction for the tabular arms (tree models, ridge)"""

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.feature_engineering import apply_feature_engineering, parse_features


def get_engineered_row(
    history: pd.DataFrame,
    raw_row: pd.DataFrame,
    engineering_steps: list[dict],
    frequency: str | None,
) -> pd.DataFrame:
    """Engineered lag and rolling mean values of the row appended after `history`"""
    extended = pd.concat([history, raw_row])
    engineered = apply_feature_engineering(extended, engineering_steps, frequency=frequency)
    return engineered.iloc[-1].to_frame().T.reset_index(drop=True)


def predict_timeinterval(
    model,
    x_test: pd.DataFrame,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    feature_to_predict: str,
    frequency: str | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Predicts `x_test` row by row; each prediction becomes history for the next row's lag and rolling mean features.

    Args:
        model: fitted model with a `predict` method.
        x_test: feature rows to predict; engineered columns are recomputed, base columns are used as given.
        x_train: training features, the starting history.
        y_train: columns of the training frame that are not features, including the target.
        feature_to_predict: target column name the predictions are stored under.
        frequency: sampling step, turns durations such as '24h' into rows. None reads the number in a
            feature name as a row count, which is the same thing for hourly data.

    Returns:
        The predictions and the history frame including the predicted rows.
    """
    column_order = x_train.columns.tolist()
    engineering_steps = [
        step for step in parse_features(column_order) if step["type"] != "datetime"
    ]

    history = pd.concat([y_train, x_train], axis=1)
    predictions = []

    for position in range(len(x_test)):
        raw_row = x_test.iloc[position].to_frame().T.reset_index(drop=True)
        engineered = get_engineered_row(history, raw_row, engineering_steps, frequency)
        row = pd.concat(
            [raw_row.drop(columns=engineered.columns, errors="ignore"), engineered], axis=1
        )[column_order]

        prediction = model.predict(row)
        target_cell = pd.DataFrame([prediction], columns=[feature_to_predict])
        history = pd.concat([history, pd.concat([target_cell, row], axis=1)])
        predictions.append(prediction)

    return np.concatenate(predictions) if predictions else np.array([]), history
