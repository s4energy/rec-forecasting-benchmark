import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from scripts.figures import make_evaluation_figures

ORDER = ["seasonal_naive_168", "ridge", "xgboost", "lightgbm"]


def test_weather_cost_forest_keeps_the_control_and_skips_nan_rows(monkeypatch, tmp_path):
    table = pd.DataFrame({"target": "generation", "arm": ORDER, "ratio": [np.nan, 1.1, 1.02, 0.99],
                          "ci_low": [np.nan, 1.0, 1.0, 0.95], "ci_high": [np.nan, 1.2, 1.05, 1.03],
                          "n_same_sign": [np.nan, 20, 21, 12], "n_communities": [0, 23, 23, 23]})
    drawn = {}

    def capture(fig, out_dir, kind, target, tag, written):
        drawn[kind] = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]

    monkeypatch.setattr(make_evaluation_figures, "save", capture)
    make_evaluation_figures.forest_figures(table, "weathercost", "t", ORDER, None, "x", tmp_path, [])
    make_evaluation_figures.forest_figures(table, "roster", "t", ORDER, "xgboost", "x", tmp_path, [])
    assert drawn["weathercost"] == ["ridge", "xgboost", "lightgbm"]
    assert drawn["roster"] == ["ridge", "lightgbm"]
