"""On synthetic accumulations, ECMWF ssrd de-accumulated and NOAA running means (6-h reset) de-averaged
give back the true interval-mean flux, stamped at the interval end."""

import numpy as np
import pandas as pd
import pytest

from rec_forecasting_benchmark.weather_study import radiation

INIT = pd.Timestamp("2025-06-01 00:00", tz="UTC")
TRUE_HOURLY = np.array([0, 0, 0, 0, 50, 150, 300, 450, 600, 700, 760, 800, 790, 740, 650, 520, 380, 220, 90, 10, 0,
                        0, 0, 0] * 2, dtype=float)  # mean flux of hour (h-1, h], h = 1..48


def mean_over(start_h: int, end_h: int) -> float:
    return float(TRUE_HOURLY[start_h:end_h].mean())


def raw_rows(steps, values, step_ranges=None, member=None):
    return pd.DataFrame({"init_utc": INIT, "site": "s", "sampling": "bilinear", "member": member, "var": "ghi",
                         "lead_h": steps, "valid_utc": [INIT + pd.Timedelta(hours=s) for s in steps],
                         "value": values, "units": "x",
                         "step_range": step_ranges if step_ranges is not None else [f"0-{s}" for s in steps]})


def test_ecmwf_accumulation_is_differenced_into_window_means():
    steps = list(range(0, 49, 3))
    accumulated = [TRUE_HOURLY[:s].sum() * 3600.0 for s in steps]
    flux = radiation.interval_mean_flux(raw_rows(steps, accumulated), "ecmwf")
    assert flux["lead_h"].tolist() == steps[1:]
    assert (flux["window_h"] == 3).all()
    expected = [mean_over(s - 3, s) for s in steps[1:]]
    np.testing.assert_allclose(flux["value"], expected, atol=1e-9)
    assert (flux["units"] == "W m-2").all()


def test_ecmwf_without_the_step_zero_field_starts_from_zero():
    steps = list(range(6, 49, 6))
    accumulated = [TRUE_HOURLY[:s].sum() * 3600.0 for s in steps]
    flux = radiation.interval_mean_flux(raw_rows(steps, accumulated), "ecmwf")
    np.testing.assert_allclose(flux["value"], [mean_over(s - 6, s) for s in steps], atol=1e-9)


def noaa_running_means(steps):
    values, ranges = [], []
    for s in steps:
        reset = 6 * ((s - 1) // 6)
        values.append(mean_over(reset, s))
        ranges.append(f"{reset}-{s} hour ave fcst")
    return values, ranges


def test_gfs_hourly_running_means_are_de_averaged_to_hourly_means():
    steps = list(range(1, 49))
    values, ranges = noaa_running_means(steps)
    flux = radiation.interval_mean_flux(raw_rows(steps, values, ranges), "noaa")
    np.testing.assert_allclose(flux["value"], TRUE_HOURLY[:48], atol=1e-9)
    assert (flux["window_h"] == 1).all()


def test_gefs_three_hourly_windows_split_the_six_hour_mean():
    steps = list(range(3, 49, 3))
    values, ranges = noaa_running_means(steps)
    flux = radiation.interval_mean_flux(raw_rows(steps, values, ranges, member=3), "noaa")
    np.testing.assert_allclose(flux["value"], [mean_over(s - 3, s) for s in steps], atol=1e-9)
    assert flux["member"].tolist() == [3] * len(steps)


def test_a_gap_in_the_steps_across_a_reset_gives_no_value():
    steps = [3, 9]
    values, ranges = noaa_running_means(steps)
    flux = radiation.interval_mean_flux(raw_rows(steps, values, ranges), "noaa")
    assert np.isnan(flux.set_index("lead_h").loc[9, "value"])


def test_noaa_radiation_without_an_averaging_window_is_refused():
    with pytest.raises(ValueError, match="hour ave"):
        radiation.interval_mean_flux(raw_rows([6], [100.0], ["6 hour fcst"]), "noaa")


def test_temperature_is_converted_from_kelvin_only():
    frame = raw_rows([3], [290.15]).assign(var="t2m", units="K")
    assert radiation.temperature_celsius(frame)["value"].iloc[0] == pytest.approx(17.0)
    with pytest.raises(ValueError):
        radiation.temperature_celsius(frame.assign(units="C"))
