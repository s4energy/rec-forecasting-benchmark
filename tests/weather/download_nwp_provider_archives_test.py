"""download_nwp_provider_archives: configurable channels, an index miss is recorded instead of skipped, and every
row carries paramId, shortName, units and stepRange read from the GRIB message."""

import json

import eccodes
import pandas as pd
import pytest

from scripts.weather import download_nwp_provider_archives as downloader

EXTRA_CHANNELS = ["dew_point_temp", "uu", "vv", "sea_level_pressure", "precipitation"]


def grib_message(param_id: int, end_step: int = 6, value: float = 1.0) -> bytes:
    handle = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(handle, "paramId", param_id)
        if eccodes.codes_get(handle, "stepType") == "accum":
            eccodes.codes_set(handle, "endStep", end_step)
        else:
            eccodes.codes_set(handle, "step", end_step)
        eccodes.codes_set_values(handle, [value] * eccodes.codes_get(handle, "numberOfValues"))
        return eccodes.codes_get_message(handle)
    finally:
        eccodes.codes_release(handle)


def index_text(params: list[str]) -> str:
    return "\n".join(json.dumps({"param": param, "_offset": 100 * position, "_length": 50})
                     for position, param in enumerate(params)) + "\n"


class FakeResponse:
    def __init__(self, text="", content=b""):
        self.text, self.content, self.status_code = text, content, 200


def test_default_channels_are_the_existing_archive():
    assert downloader.DEFAULT_CHANNELS == ["grad", "temp"]
    assert downloader.resolve_channels("aifs", ["grad", "temp"]) == {"grad": "ssrd", "temp": "2t"}
    assert downloader.resolve_channels("ifs", ["grad", "temp"]) == {"grad": "ssrd", "temp": "2t"}


def test_aifs_extra_channels_map_to_the_ecmwf_short_names():
    assert downloader.resolve_channels("aifs", EXTRA_CHANNELS) == {
        "dew_point_temp": "2d", "uu": "10u", "vv": "10v", "sea_level_pressure": "msl", "precipitation": "tp"}


def test_an_unknown_channel_refuses():
    with pytest.raises(ValueError, match="cloud"):
        downloader.resolve_channels("aifs", ["grad", "cloud"])
    with pytest.raises(ValueError):
        downloader.resolve_channels("gfs", ["precipitation"])


def test_grib_message_keys_read_the_message_not_an_assumption():
    keys = downloader.grib_message_keys(grib_message(228228, end_step=24))
    assert keys == {"param_id": 228228, "short_name": "tp", "grib_units": "kg m**-2", "grib_step_range": "0-24"}
    instantaneous = downloader.grib_message_keys(grib_message(168, end_step=6))
    assert instantaneous["short_name"] == "2d" and instantaneous["grib_step_range"] == "6"


def test_sample_decodes_a_field_and_converts_kelvin(tmp_path):
    sites = pd.DataFrame({"site": ["a", "b"], "lat": [60.0, 45.0], "lon": [0.0, 10.0]})
    values, meta = downloader.sample(grib_message(168, end_step=6, value=280.15), sites)
    assert meta["units"] == "degree_Celsius" and meta["short_name"] == "2d" and meta["param_id"] == 168
    assert values.round(6).tolist() == [7.0, 7.0]
    values, meta = downloader.sample(grib_message(228228, end_step=12, value=3.5), sites)
    assert meta["units"] == "kg m**-2" and meta["grib_step_range"] == "0-12" and values.tolist() == [3.5, 3.5]


def fake_get(index_params, messages):
    def get(url, headers=None, tries=None):
        if url.endswith(".index"):
            return FakeResponse(text=index_text(index_params))
        offset = int(headers["Range"].split("=")[1].split("-")[0])
        return FakeResponse(content=messages[index_params[offset // 100]])
    return get


def test_fetch_step_rows_carry_the_grib_keys(monkeypatch):
    messages = {"tp": grib_message(228228, end_step=6, value=2.0), "msl": grib_message(151, end_step=6, value=1e5)}
    monkeypatch.setattr(downloader, "get", fake_get(["msl", "tp"], messages))
    sites = pd.DataFrame({"site": ["a"], "lat": [60.0], "lon": [0.0]})
    rows = downloader.fetch_step("aifs", pd.Timestamp("2025-03-01"), "12", 6, sites,
                                 ["sea_level_pressure", "precipitation"])
    frame = pd.DataFrame(rows)
    assert frame.set_index("channel")["param_id"].to_dict() == {"sea_level_pressure": 151, "precipitation": 228228}
    assert frame.set_index("channel")["grib_step_range"].to_dict() == {"sea_level_pressure": "6",
                                                                       "precipitation": "0-6"}
    assert (frame["step_range"] == "0-6").all()
    assert str(frame["run_time"].iloc[0]) == "2025-03-01 12:00:00+00:00"


def test_a_field_absent_from_the_index_raises_with_every_miss(monkeypatch):
    messages = {"2t": grib_message(167, end_step=6, value=280.0)}
    monkeypatch.setattr(downloader, "get", fake_get(["2t"], messages))
    sites = pd.DataFrame({"site": ["a"], "lat": [60.0], "lon": [0.0]})
    with pytest.raises(downloader.MissingField) as raised:
        downloader.fetch_step("aifs", pd.Timestamp("2025-03-01"), "12", 6, sites, ["temp", "uu", "precipitation"])
    assert raised.value.missing == [dict(step=6, channel="uu", param="10u"),
                                    dict(step=6, channel="precipitation", param="tp")]


def test_main_writes_a_missing_record_instead_of_a_partial_day(monkeypatch, tmp_path):
    messages = {"2t": grib_message(167, end_step=6, value=280.0)}
    monkeypatch.setattr(downloader, "get", fake_get(["2t"], messages))
    sites_csv = tmp_path / "sites.csv"
    pd.DataFrame({"site": ["a"], "lat": [60.0], "lon": [0.0]}).to_csv(sites_csv, index=False)
    argv = ["x", "--product", "aifs", "--weather_sites_csv", str(sites_csv), "--output_dir", str(tmp_path / "out"),
            "--start", "2025-03-01", "--end", "2025-03-02", "--cycle", "12", "--max_lead", "6",
            "--n_workers", "1", "--channels", "temp,uu"]
    monkeypatch.setattr("sys.argv", argv)
    assert downloader.main() == 1
    out = tmp_path / "out" / "aifs"
    assert not (out / "20250301.parquet").exists()
    record = json.loads((out / "20250301.missing.json").read_text())
    assert record == [dict(step=0, channel="uu", param="10u"), dict(step=6, channel="uu", param="10u")]
    provenance = json.loads((out / downloader.PROVENANCE_FILE).read_text())
    assert list(provenance)[:6] == ["git_commit", "git_dirty", "device", "model_class", "seed", "config"]
    assert provenance["last_invocation"]["incomplete"] == 1


def test_main_writes_a_complete_day(monkeypatch, tmp_path):
    messages = {"2t": grib_message(167, end_step=6, value=280.0), "10u": grib_message(165, end_step=6, value=3.0)}
    monkeypatch.setattr(downloader, "get", fake_get(["2t", "10u"], messages))
    sites_csv = tmp_path / "sites.csv"
    pd.DataFrame({"site": ["a", "b"], "lat": [60.0, 45.0], "lon": [0.0, 10.0]}).to_csv(sites_csv, index=False)
    monkeypatch.setattr("sys.argv", ["x", "--product", "aifs", "--weather_sites_csv", str(sites_csv), "--output_dir",
                                     str(tmp_path / "out"), "--start", "2025-03-01", "--end", "2025-03-02",
                                     "--cycle", "12", "--max_lead", "12", "--n_workers", "2", "--channels", "temp,uu"])
    assert downloader.main() == 0
    day = pd.read_parquet(tmp_path / "out" / "aifs" / "20250301.parquet")
    assert len(day) == 2 * 3 * 2
    assert set(day["short_name"]) == {"2t", "10u"}
