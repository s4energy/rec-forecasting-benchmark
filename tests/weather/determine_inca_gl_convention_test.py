"""The INCA radiation-convention check on synthetic files, without network: an INCA series that is the clear-sky state
at t must read as instantaneous, and the TAWES control (hourly interval-end means) must lie about +30 min late."""

import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.weather_study.tawes import clear_sky_ghi

ENTRY_POINT = pathlib.Path(__file__).resolve().parents[2] / "src/scripts/weather/determine_inca_gl_convention.py"
LAT, LON = 0.0, 0.0
SITE = "0.0000_0.0000"
STATION = "900001"
START, END = "2025-03-01", "2025-03-11"


def load_entry_point():
    spec = importlib.util.spec_from_file_location("determine_inca_gl_convention", ENTRY_POINT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_inputs(root: pathlib.Path) -> None:
    pd.DataFrame({"community_code": ["S01"], "latitude": [LAT], "longitude": [LON]}).to_csv(root / "sites.csv",
                                                                                          index=False)
    hours = pd.date_range(START, END, freq="h", tz="UTC", inclusive="left")
    (root / "inca").mkdir()
    pd.DataFrame({"time": hours, "grad": clear_sky_ghi(hours, LAT, LON), "temp": 20.0}).to_parquet(
        root / "inca" / f"inca_{SITE}.parquet")

    tawes = root / "tawes"
    (tawes / "10min").mkdir(parents=True)
    stamps = pd.date_range(START, END, freq="10min", tz="UTC", inclusive="left")
    # 10-min interval-end stamps: the mean over (s-10min, s] from one-minute clear-sky values
    minutes = pd.date_range(stamps[0] - pd.Timedelta(minutes=9), stamps[-1], freq="1min", tz="UTC")
    per_minute = pd.Series(clear_sky_ghi(minutes, LAT, LON), index=minutes)
    cglo = per_minute.groupby(per_minute.index.ceil("10min")).mean().reindex(stamps)
    ten_minute_path = tawes / "10min" / f"tawes_{STATION}_10min.parquet"
    pd.DataFrame({"time": stamps, "cglo": cglo.to_numpy()}).to_parquet(ten_minute_path)
    hourly = cglo.groupby(cglo.index.ceil("h")).agg(["mean", "size"])
    hourly = hourly[hourly["size"] == 6]["mean"]
    pd.DataFrame({"time_utc": hourly.index, "ghi": hourly.to_numpy()}).to_parquet(tawes / f"tawes_{STATION}.parquet")
    pd.DataFrame({"station_id": [STATION], "site": [SITE], "distance_km": [1.0], "station_lat": [LAT],
                  "station_lon": [LON]}).to_csv(tawes / "station_site_map.csv", index=False)


def test_instantaneous_inca_is_recognised_and_the_station_control_lies_half_an_hour_late(tmp_path):
    write_inputs(tmp_path)
    output_dir = tmp_path / "out"
    exit_code = load_entry_point().main([
        "--sites_csv", str(tmp_path / "sites.csv"), "--inca_dir", str(tmp_path / "inca"),
        "--tawes_dir", str(tmp_path / "tawes"), "--output_dir", str(output_dir), "--start", START, "--end", END])
    assert exit_code == 0
    summary = json.loads((output_dir / "inca_gl_convention.json").read_text())
    assert summary["sites"] == 1 and summary["near_sites"] == 1
    assert summary["inca_centroid_convention"] == "instant_or_centred_t"
    assert abs(summary["inca_centroid_shift_minutes_median"]) < 5
    assert 20 < summary["tawes_control_shift_minutes_median"] < 40
    # a smooth curve cannot separate the instant from the centred mean, only from the two one-sided means
    assert set(summary["best_window_votes_by_rmse"]) <= {"instant_t", "mean_centred_t"}
    rmse, corr = summary["mean_rmse_by_window"], summary["mean_corr_by_window"]
    assert max(rmse["instant_t"], rmse["mean_centred_t"]) < min(rmse["mean_end_t"], rmse["mean_start_t"]) / 3
    assert corr["instant_t"] > corr["mean_end_t"]
    sites = pd.read_csv(output_dir / "inca_gl_convention_sites.csv")
    assert sites["inca_n_clear_days"].iloc[0] == 10 and np.isfinite(sites["corr_instant_t"].iloc[0])
    for name in ("inca_gl_convention.json", "inca_gl_convention_sites.csv"):
        sidecar = json.loads((output_dir / f"{name}.provenance.json").read_text())
        assert sidecar["licence_id"] == "CC-BY-4.0" and sidecar["file"] == name
