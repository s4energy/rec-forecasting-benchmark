"""The chronos point forecast is the configured quantile column; `predictions` is the median in
chronos-forecasting 2.3.1 and never stands in for it."""

import numpy as np
import pandas as pd
from rec_forecasting_benchmark.models.chronos_model import ChronosModel


def test_quantile_column_is_read_not_predictions():
    model = ChronosModel(["time"], "load", {"quantile_level": 0.5, "device": "cpu"})
    forecast = pd.DataFrame({"item_id": "s", "predictions": np.full(3, 7.0), "0.5": np.full(3, 3.0)})
    column = model._get_quantile_column(forecast)
    assert column == "0.5"
    assert forecast[column].tolist() == [3.0, 3.0, 3.0]
