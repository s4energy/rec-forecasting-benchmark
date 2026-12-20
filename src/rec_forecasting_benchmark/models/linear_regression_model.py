"""Ridge regression on the identical feature matrix the tree arms receive.

The arm separates the effect of the feature engineering from that of the model class: it runs
through the same recursive prediction path as the tree models, so the target lags inside the
horizon are regenerated from its own predictions exactly as they are for XGBoost.

Features are mean imputed and standardised before the ridge fit, because the linear model,
unlike the tree libraries, cannot consume missing values and the penalty is only meaningful
on a common scale. A column that is missing throughout the window is kept as a zero column,
so the coefficient vector always lines up with the configured features. The solver is the closed
form cholesky solution, so the fit is deterministic and `random_state` has no effect.
"""

import numpy as np
import pandas as pd
from rec_forecasting_benchmark.models.BaseModel import TreeModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DEFAULT_ALPHA = 1.0
DEFAULT_FIT_INTERCEPT = True


def _to_float_matrix(feature_frame: pd.DataFrame) -> np.ndarray:
    return np.asarray(feature_frame, dtype=float)


class LinearRegressionModel(TreeModel):
    """Ridge regression behind a mean imputer and a standard scaler"""

    def __init__(self, features: list[str], target: str, params: dict | None = None):
        params = dict(params or {})
        super().__init__(features, target, params)

        self.alpha = float(params.get("alpha", DEFAULT_ALPHA))
        self.fit_intercept = bool(params.get("fit_intercept", DEFAULT_FIT_INTERCEPT))
        self.model = Pipeline(
            [
                ("to_float", FunctionTransformer(_to_float_matrix)),
                ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                ("scale", StandardScaler()),
                (
                    "ridge",
                    Ridge(
                        alpha=self.alpha,
                        fit_intercept=self.fit_intercept,
                        solver="cholesky",
                    ),
                ),
            ]
        )

    def get_coefficients(self) -> pd.Series:
        """Coefficients on the standardised feature scale, indexed by feature name"""
        return pd.Series(self.model.named_steps["ridge"].coef_, index=self.features)

    def plot_interpretability(self) -> dict:
        """No interpretability output; returns an empty dict"""
        return {}
