import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run import post_issue_weather_fill


def hourly_temperature(start="2025-06-01", hours=24 * 20):
    time = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(dict(time=time, temp=np.linspace(10.0, 20.0, hours)))


def origins():
    return pd.date_range("2025-06-10", "2025-06-15", freq="D").tz_localize("Europe/Vienna")


def test_gap_spanning_the_issue_flags_that_origin_only():
    weather = hourly_temperature()
    # origin 2025-06-12 issues 2025-06-13 03:00 local = 01:00 UTC; gap 2025-06-12 22:00 .. 2025-06-13 04:00 UTC
    gap = (weather.time >= "2025-06-12 22:00Z") & (weather.time <= "2025-06-13 04:00Z")
    weather.loc[gap, "temp"] = np.nan
    found = post_issue_weather_fill.origins_with_post_issue_fill(weather, 0.2, 0.6, origins(), context_hours=48,
                                                                 weather_columns=("temp",))
    assert [o.date().isoformat() for o in found.origin] == ["2025-06-12"]
    assert found.n_hours_changed.iloc[0] == 3  # 22:00, 23:00, 00:00 UTC lie before the issue
    assert found.columns_changed.iloc[0] == "temp"


def test_gap_closed_before_the_issue_is_causal():
    weather = hourly_temperature()
    gap = (weather.time >= "2025-06-12 05:00Z") & (weather.time <= "2025-06-12 09:00Z")
    weather.loc[gap, "temp"] = np.nan
    found = post_issue_weather_fill.origins_with_post_issue_fill(weather, 0.2, 0.6, origins(), context_hours=48,
                                                                 weather_columns=("temp",))
    assert found.empty


def test_no_gap_no_rows():
    found = post_issue_weather_fill.origins_with_post_issue_fill(hourly_temperature(), 0.2, 0.6, origins(),
                                                                 weather_columns=("temp",))
    assert found.empty and list(found.columns)[0] == "origin"
