"""TAWES: an INDIVIDUAL station that belongs to a COMBINED group serves the group's values and is not a
separate candidate; 10-min interval-end stamps are recognised as such and aggregated to complete hours.
The station ids are fictitious."""

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.weather_study import tawes


def test_part_of_a_combined_group_is_not_a_candidate():
    metadata = {"stations": [
        dict(id=900001, group_id=None, name="a", state="s", lat=0.0, lon=0.0, altitude=200, has_global_radiation=True,
             valid_from="1994-01-01T00:00:00+00:00", valid_to="2100-12-31T00:00:00+00:00"),
        dict(id=900002, group_id=900001, name="a", state="s", lat=0.0, lon=0.0, altitude=200,
             has_global_radiation=True, valid_from="2003-07-04T00:00:00+00:00",
             valid_to="2100-12-31T00:00:00+00:00"),
        dict(id=900003, group_id=None, name="b", state="s", lat=0.2, lon=0.9, altitude=460,
             has_global_radiation=True, valid_from="2006-01-01T00:00:00+00:00",
             valid_to="2100-12-31T00:00:00+00:00")]}
    chosen = tawes.radiation_stations(metadata, pd.Timestamp("2024-12-01", tz="UTC"),
                                      pd.Timestamp("2026-10-01", tz="UTC"))
    assert chosen["station_id"].tolist() == ["900001", "900003"]


def test_interval_end_stamps_are_measured_and_aggregated_to_complete_hours():
    start, end = pd.Timestamp("2025-03-01", tz="UTC"), pd.Timestamp("2025-03-06", tz="UTC")
    stamps = pd.date_range(start + pd.Timedelta(minutes=10), end, freq="10min")
    minutes = pd.date_range(stamps[0] - pd.Timedelta(minutes=9), stamps[-1], freq="1min")
    per_minute = pd.Series(tawes.clear_sky_ghi(minutes, 0.0, 0.0), index=minutes)
    cglo = per_minute.groupby(per_minute.index.ceil("10min")).mean().reindex(stamps).to_numpy()
    frame = pd.DataFrame({"time": stamps, "cglo": cglo, "cglo_flag": 20, "tl": 15.0, "tl_flag": 20})
    frame = frame.drop(index=[100])

    measured = tawes.stamp_offset_minutes(frame, 0.0, 0.0)
    assert measured["n_clear_days"] >= 4
    assert tawes.convention_from_shift(measured["median_shift_minutes"]) == "interval_end"

    hourly = tawes.hourly_series(frame, "interval_end", start, end)
    assert len(hourly) == 5 * 24 and hourly["time_utc"].iloc[0] == start + pd.Timedelta(hours=1)
    incomplete = hourly["ghi_n"] < 6
    assert incomplete.sum() == 1 and hourly.loc[incomplete, "ghi"].isna().all()
    first_hour = hourly.iloc[0]
    assert np.isclose(first_hour["ghi"], np.mean(cglo[:6])) and first_hour["ghi_n_checked"] == 6
