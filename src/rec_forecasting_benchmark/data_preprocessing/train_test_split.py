"""Blanks the engineered lag and rolling-mean columns of the test rows, so the recursive prediction regenerates them."""

import numpy as np
import pandas as pd


def set_test_values_to_nan(
    x_test: pd.DataFrame,
    base_features: list[str],
    engineered_features: list[str] = None,
) -> pd.DataFrame:
    """Sets the lag and rolling-mean columns of `base_features` to NaN from the second test row on,
    so the recursive prediction regenerates them; the first row keeps its observed values."""
    if engineered_features is None:
        engineered_features = ["lag", "mean"]

    x_test_nan = x_test.copy().reset_index(drop=True)

    cols_to_set_nan = []
    for col in x_test_nan.columns:
        if any(col.startswith(base) for base in base_features) and any(
            f"_{eng}_" in col for eng in engineered_features
        ):
            cols_to_set_nan.append(col)
    x_test_nan.loc[1:, cols_to_set_nan] = np.nan
    return x_test_nan
