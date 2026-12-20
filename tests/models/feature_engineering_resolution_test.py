"""Guards the resolution aware feature engineering against silently changing hourly results.

Feature suffixes like `_lag_24h` are durations, converted to rows with the sampling step. Every
configuration in the repository is hourly, so the conversion must be a no-op there - that is what
these tests pin down.
"""

import numpy as np
import pandas as pd
import pytest
from rec_forecasting_benchmark.feature_engineering import (
    apply_feature_engineering,
    get_required_nan_cutoff,
    get_steps_for_duration,
    parse_features,
)

X_FEATURES = [
    "temp",
    "grad",
    "grad_lag_1h",
    "grad_lag_24h",
    "total_consumption_lag_72h",
    "total_consumption_lag_336h",
    "total_consumption_mean_24",
    "total_consumption_mean_168",
    "total_consumption_std_168",
    "total_consumption_median_336",
    "hour",
    "hour_sin",
    "weekday_cos",
    "is_weekend",
]


def get_hourly_frame(rows: int = 1500) -> pd.DataFrame:
    times = pd.date_range("2025-01-01", periods=rows, freq="h", tz="UTC")
    generator = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "time": times,
            "total_consumption": generator.normal(100, 20, rows),
            "temp": generator.normal(10, 5, rows),
            "grad": generator.normal(200, 80, rows),
        }
    )


def get_quarter_hourly_frame(rows: int = 6000) -> pd.DataFrame:
    hourly = get_hourly_frame(rows)
    hourly["time"] = pd.date_range("2025-01-01", periods=rows, freq="15min", tz="UTC")
    return hourly


def test_hourly_features_are_unchanged_by_the_frequency_argument():
    """The conversion must not move a single value for hourly data"""
    frame = get_hourly_frame()
    parsed = parse_features(X_FEATURES)

    without_frequency = apply_feature_engineering(frame.copy(), parsed)
    with_frequency = apply_feature_engineering(frame.copy(), parsed, frequency="1h")

    pd.testing.assert_frame_equal(
        without_frequency.sort_index(axis=1), with_frequency.sort_index(axis=1)
    )


def test_hourly_cutoff_is_unchanged_by_the_frequency_argument():
    parsed = parse_features(X_FEATURES)
    assert get_required_nan_cutoff(parsed) == get_required_nan_cutoff(parsed, frequency="1h")
    assert get_required_nan_cutoff(parsed) == 336


def test_lag_duration_scales_with_the_sampling_step():
    """A 24h lag has to consume 96 rows on quarter hourly data"""
    frame = get_quarter_hourly_frame()
    parsed = parse_features(["grad_lag_24h"])

    engineered = apply_feature_engineering(frame.copy(), parsed, frequency="15min")
    expected = frame["grad"].shift(96)

    np.testing.assert_allclose(
        engineered["grad_lag_24h"].to_numpy(), expected.to_numpy(), equal_nan=True
    )


def test_cutoff_scales_with_the_sampling_step():
    parsed = parse_features(X_FEATURES)
    assert get_required_nan_cutoff(parsed, frequency="15min") == 336 * 4


def test_rolling_window_without_unit_stays_a_row_count():
    """A window without a unit is a row count"""
    parsed = parse_features(["total_consumption_mean_168"])
    assert parsed[0]["window_unit"] is None
    assert get_steps_for_duration(168, None, "15min") == 168


def test_rolling_window_with_unit_is_converted():
    parsed = parse_features(["total_consumption_mean_168h"])
    assert parsed[0]["window_unit"] == "h"
    assert get_steps_for_duration(168, "h", "15min") == 168 * 4


def test_duration_that_does_not_divide_the_step_is_rejected():
    with pytest.raises(ValueError, match="whole multiple"):
        get_steps_for_duration(1, "min", "15min")
