import numpy as np
import pandas as pd

from rec_forecasting_benchmark.weather_study import nwp_cycle_comparison as cycles


def run_frame(run_time, steps, irradiance, temperature, site="0.2,0.6"):
    run_time = pd.Timestamp(run_time, tz="UTC")
    rows = []
    for step in steps:
        valid = run_time + pd.Timedelta(hours=step)
        rows.append(dict(site=site, valid_time=valid, step_hours=step, channel="grad", value=irradiance * 21600 * step / 6))
        rows.append(dict(site=site, valid_time=valid, step_hours=step, channel="temp", value=temperature))
    return pd.DataFrame(rows)


def test_window_mean_irradiance_from_accumulation():
    windows = cycles.window_values_from_run(run_frame("2025-06-10 12:00", [0, 6, 12], 300.0, 20.0))
    grad = windows[windows.channel == "grad"].sort_values("valid_time")
    assert np.allclose(grad.value, [300.0, 300.0]) and len(grad) == 2


def test_weather_study_conversion_kelvin_and_site_and_sampling():
    raw = pd.DataFrame(dict(site=["0.2_0.6"] * 2, var=["t2m", "t2m"], lead_h=[6, 6], value=[293.15, 999.0],
                            sampling=["nearest", "bilinear"], valid_utc=[pd.Timestamp("2025-06-11", tz="UTC")] * 2))
    long = cycles.weather_study_run_to_long(raw)
    assert len(long) == 1 and long.site.iloc[0] == "0.2,0.6" and np.isclose(long.value.iloc[0], 20.0)


def test_lead_window_covers_two_local_days_in_utc():
    times = cycles.lead_window_valid_times(pd.Timestamp("2025-06-10"))
    assert times[0] == pd.Timestamp("2025-06-11 00:00", tz="UTC")
    assert times[-1] == pd.Timestamp("2025-06-12 18:00", tz="UTC") and len(times) == 8


def test_paired_errors_and_summary_ratio():
    valid = cycles.lead_window_valid_times(pd.Timestamp("2025-06-10"))
    run_12 = run_frame("2025-06-10 12:00", range(0, 61, 6), 300.0, 20.0)
    run_18 = run_frame("2025-06-10 18:00", range(0, 85, 6), 250.0, 19.0)
    hours = pd.date_range("2025-06-10", "2025-06-14", freq="h", tz="UTC")
    inca = pd.DataFrame(dict(time=hours, grad=200.0, temp=18.0))
    truth = cycles.inca_window_truth(inca, valid)
    paired = cycles.paired_errors(run_12, run_18, {"0.2,0.6": truth}, valid)
    summary = cycles.summarise(paired, ["channel"]).set_index("channel")
    assert summary.loc["grad", "n"] == 8
    assert np.isclose(summary.loc["grad", "mae_12"], 100.0) and np.isclose(summary.loc["grad", "mae_18"], 50.0)
    assert np.isclose(summary.loc["temp", "mae_ratio_18_to_12"], 0.5)
