"""The Quickstart path on synthetic data: the generator writes the night-producing share input, admission with the
Quickstart arguments admits the three synthetic communities and puts the one with night generation in `mixed`, and a
relative data root resolves the weather directory of a grid once."""

import pathlib
import sys

import pandas as pd
import pytest
import yaml
from rec_forecasting_benchmark.benchmark.run import data_loading, synthetic_data
from scripts.data import build_admitted_communities, make_synthetic_data

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
QUICKSTART_GRID = REPO_ROOT / "config" / "quickstart" / "grid_quickstart.yaml"
QUICKSTART_MIN_ORIGINS = "10"


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "synthetic"
    assert make_synthetic_data.main(["--output_dir", str(root)]) == 0
    yield root
    data_loading.set_data_root(None)


def test_generator_writes_one_night_producing_share_per_community(data_root):
    shares = pd.read_csv(data_root / synthetic_data.NIGHT_PRODUCING_SHARE_FILE)
    sites = data_loading.read_sites(data_root / synthetic_data.SITES_FILE)
    assert list(shares.columns) == ["community_id", "night_producing_generation_share"]
    assert shares.community_id.tolist() == sites.community_id.tolist()
    by_code = dict(zip(sites.community_code, shares.night_producing_generation_share))
    assert by_code["S01"] == by_code["S02"] == 0.0
    assert 0.05 <= by_code["S03"] <= 1.0


def test_quickstart_admission_admits_the_synthetic_communities(data_root, tmp_path, monkeypatch):
    window = yaml.safe_load(QUICKSTART_GRID.read_text())["evaluation_window"]
    output_csv = tmp_path / "outputs" / "admitted_communities.csv"
    strata_csv = tmp_path / "outputs" / "generation_strata.csv"
    monkeypatch.setattr(sys, "argv", [
        "build_admitted_communities.py", "--data_root", str(data_root),
        "--night_producing_share_csv", str(data_root / synthetic_data.NIGHT_PRODUCING_SHARE_FILE),
        "--evaluation_start", window["start"], "--evaluation_end", window["end"],
        "--min_origins", QUICKSTART_MIN_ORIGINS,
        "--output_csv", str(output_csv), "--generation_strata_csv", str(strata_csv)])
    assert build_admitted_communities.main() == 0
    admitted = pd.read_csv(output_csv).set_index("community_id").sort_index()
    assert admitted.admitted_consumption.all() and admitted.admitted_generation.all()
    assert len(admitted) == 3
    assert admitted.generation_stratum.to_dict() == {1: "pv", 2: "pv", 3: "mixed"}
    assert admitted.weather_block.notna().all()
    assert pd.read_csv(strata_csv).community_id.tolist() == [1, 2, 3]


def test_relative_data_root_resolves_the_weather_directory_once(data_root, monkeypatch):
    monkeypatch.chdir(data_root.parent)
    data_loading.set_data_root(data_root.name)
    assert data_loading.data_root() == data_root
    weather = data_loading.load_analysis_weather(1, inca_root=data_loading.analysis_weather_root({}))
    assert len(weather) > 0
