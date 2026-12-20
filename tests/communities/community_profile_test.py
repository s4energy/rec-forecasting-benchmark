"""Community profile statistics and tuning feasibility."""

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.communities import community_profile

DESCRIBE_START = "2025-06-04"
WINDOW_END = "2025-08-28"


def synthetic_hourly(consumption_of_hour, meters_of_hour=lambda hour_index: 100.0, generation_of_hour=lambda hour_index: 0.0):
    start, end = community_profile.describe_period(DESCRIBE_START, WINDOW_END)
    times = pd.date_range(start, end - pd.Timedelta(hours=1), freq="h")
    hour_index = np.arange(len(times))
    return pd.DataFrame({
        "time": times,
        "consumption": consumption_of_hour(hour_index),
        "generation": generation_of_hour(hour_index),
        "reporting_count": meters_of_hour(hour_index),
    })


def test_pure_daily_cycle_is_explained_by_hour_of_day_and_correlated_at_24h():
    hourly = synthetic_hourly(lambda hour_index: 10 + np.sin(2 * np.pi * hour_index / 24))
    profile = community_profile.describe_community(hourly, DESCRIBE_START, WINDOW_END)
    assert profile["daily_profile_share"] > 0.99
    assert profile["acf_consumption_24h"] > 0.99


def test_white_noise_has_no_daily_profile_and_no_short_lag_correlation():
    hourly = synthetic_hourly(lambda hour_index: np.random.default_rng(0).normal(10, 1, len(hour_index)))
    profile = community_profile.describe_community(hourly, DESCRIBE_START, WINDOW_END)
    assert profile["daily_profile_share"] < 0.05
    assert abs(profile["acf_consumption_1h"]) < 0.1


def test_meter_growth_from_100_to_150_is_one_half():
    hourly = synthetic_hourly(lambda hour_index: 10.0 + 0 * hour_index)
    hourly["reporting_count"] = np.where(hourly.time < hourly.time.iloc[len(hourly) // 2], 100.0, 150.0)
    profile = community_profile.describe_community(hourly, DESCRIBE_START, WINDOW_END)
    assert profile["meters_start"] == 100.0 and profile["meters_end"] == 150.0
    assert abs(profile["meter_growth"] - 0.5) < 1e-9


def test_night_generation_share_counts_local_hours_23_to_02():
    hourly = synthetic_hourly(lambda hour_index: 10.0 + 0 * hour_index)
    local_hour = hourly.time.dt.tz_convert(community_profile.TIMEZONE).dt.hour
    hourly["generation"] = np.where(local_hour.isin([23, 0, 1, 2]), 1.0, 3.0)
    profile = community_profile.describe_community(hourly, DESCRIBE_START, WINDOW_END)
    assert abs(profile["night_generation_share"] - 4 * 1.0 / (4 * 1.0 + 20 * 3.0)) < 1e-9


