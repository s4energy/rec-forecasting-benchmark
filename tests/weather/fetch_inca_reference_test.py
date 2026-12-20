"""fetch_inca_reference: the eight INCA parameters get bracket-free column names, a missing parameter
refuses, the skip rule needs every column, the per-site postcondition, and no request carries an identity."""

import pandas as pd
import pytest

from scripts.weather import fetch_inca_reference as fetcher

API_HEADER = ["time", "GL [W m-2]", "T2M [degree_Celsius]", "RH2M [percent]", "UU [m s-1]", "VV [m s-1]",
              "P0 [Pa]", "RR [kg m-2]", "TD2M [degree_Celsius]", "lat", "lon"]
ALL_PARAMETERS = ["GL", "T2M", "RH2M", "UU", "VV", "P0", "RR", "TD2M"]


def api_frame(header=API_HEADER, hours=3):
    times = pd.date_range("2025-06-10", periods=hours, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M+00:00")
    return pd.DataFrame({column: (times if column == "time" else range(hours)) for column in header})


def test_every_parameter_is_renamed_without_brackets_and_keeps_its_unit():
    frame, units = fetcher.rename_api_columns(api_frame(), ALL_PARAMETERS)
    assert list(frame.columns) == ["time", "grad", "temp", "humidity", "uu", "vv", "sea_level_pressure",
                                   "precipitation", "dew_point_temp", "lat", "lon"]
    assert units == {"GL": "W m-2", "T2M": "degree_Celsius", "RH2M": "percent", "UU": "m s-1", "VV": "m s-1",
                     "P0": "Pa", "RR": "kg m-2", "TD2M": "degree_Celsius"}
    assert not any("[" in column for column in frame.columns)


def test_the_default_parameters_are_the_inca_directory_set():
    assert fetcher.DEFAULT_PARAMETERS == ["GL", "T2M"]
    frame, _ = fetcher.rename_api_columns(api_frame(["time", "GL [W m-2]", "T2M [degree_Celsius]", "lat", "lon"]),
                                          fetcher.DEFAULT_PARAMETERS)
    assert list(frame.columns) == ["time", "grad", "temp", "lat", "lon"]


def test_a_parameter_the_api_did_not_return_refuses():
    with pytest.raises(KeyError, match="RR"):
        fetcher.rename_api_columns(api_frame(["time", "GL [W m-2]", "lat", "lon"]), ["GL", "RR"])


def test_the_url_lists_every_parameter_and_carries_no_identity():
    url = fetcher.window_url(0.5, 0.6, pd.Timestamp("2025-06-10", tz="UTC"),
                             pd.Timestamp("2025-06-10 23:00", tz="UTC"), ALL_PARAMETERS)
    assert all(f"parameters={parameter}&" in url for parameter in ALL_PARAMETERS)
    assert "start=2025-06-10T00:00&end=2025-06-10T23:00" in url
    for marker in ("mail", "@", "user", "token", "key="):
        assert marker not in url.lower()


def test_fetch_window_converts_time_to_utc(monkeypatch):
    monkeypatch.setattr(fetcher.pd, "read_csv", lambda url: api_frame())
    frame, _ = fetcher.fetch_window(0.5, 0.6, pd.Timestamp("2025-06-10", tz="UTC"),
                                    pd.Timestamp("2025-06-10 02:00", tz="UTC"), ALL_PARAMETERS)
    assert str(frame["time"].dt.tz) == "UTC" and len(frame) == 3


def test_skip_needs_the_span_and_every_column(tmp_path):
    target = tmp_path / "inca_x.parquet"
    start, end = pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-01-02", tz="UTC")
    times = pd.date_range(start, end, freq="h", inclusive="left")
    pd.DataFrame({"time": times, "grad": 0.0, "temp": 0.0}).to_parquet(target)
    assert fetcher.file_covers(target, start, end, ["grad", "temp"])
    assert not fetcher.file_covers(target, start, end, ["grad", "temp", "precipitation"])
    assert not fetcher.file_covers(target, start, end + pd.Timedelta(days=1), ["grad", "temp"])
    assert not fetcher.file_covers(tmp_path / "absent.parquet", start, end, ["grad"])


def test_postcondition_names_duplicates_and_absent_hours():
    start, end = pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-01-01 05:00", tz="UTC")
    times = pd.date_range(start, end, freq="h", inclusive="left")
    assert fetcher.site_postcondition(pd.DataFrame({"time": times}), start, end) == []
    broken = pd.DataFrame({"time": times[[0, 0, 1, 2]]})
    problems = fetcher.site_postcondition(broken, start, end)
    assert any("duplicate" in p for p in problems) and any("absent" in p for p in problems)
