"""The synthetic generator is deterministic, writes the documented schema and carries the properties
the pipeline relies on: non-negative energy, no PV at night, absent quarter hours, a forecast tier
keyed by issue time whose error grows with lead time."""

import json

import numpy as np
import pandas as pd
import pytest
from rec_forecasting_benchmark.benchmark.run import data_loading, masks, synthetic_data
from scripts.data import make_synthetic_data

START, END = "2024-01-01", "2024-04-30"
NIGHT_LOCAL_HOURS = [22, 23, 0, 1, 2, 3]
AUSTRIA_LATITUDES, AUSTRIA_LONGITUDES = (46.0, 49.2), (9.4, 17.3)


@pytest.fixture(scope="module")
def dataset():
    return synthetic_data.generate_synthetic_dataset(n_communities=3, start=START, end=END, seed=7,
                                                     missing_quarter_hours=7)


def local_hours(times) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(times).tz_convert(synthetic_data.LOCAL_TIMEZONE).hour)


def hourly_by_min_count_rule(frame: pd.DataFrame) -> pd.DataFrame:
    quarter_hours = frame.set_index("time")
    resampled = quarter_hours.resample("h")
    return pd.DataFrame({
        "consumption": resampled[synthetic_data.CONSUMPTION_COLUMN].sum(min_count=4),
        "generation": resampled[synthetic_data.GENERATION_COLUMN].sum(min_count=4),
    })


def test_same_seed_same_data_other_seed_other_data(dataset):
    again = synthetic_data.generate_synthetic_dataset(n_communities=3, start=START, end=END, seed=7,
                                                      missing_quarter_hours=7)
    other = synthetic_data.generate_synthetic_dataset(n_communities=3, start=START, end=END, seed=8,
                                                      missing_quarter_hours=7)
    for code, frame in dataset.communities.items():
        pd.testing.assert_frame_equal(frame, again.communities[code])
        assert not frame[synthetic_data.CONSUMPTION_COLUMN].equals(other.communities[code][synthetic_data.CONSUMPTION_COLUMN])
    for key, frame in dataset.analysis_weather.items():
        pd.testing.assert_frame_equal(frame, again.analysis_weather[key])
        pd.testing.assert_frame_equal(dataset.forecast_tier[key], again.forecast_tier[key])


def test_community_does_not_depend_on_how_many_are_generated(dataset):
    fewer = synthetic_data.generate_synthetic_dataset(n_communities=1, start=START, end=END, seed=7,
                                                      missing_quarter_hours=7)
    pd.testing.assert_frame_equal(fewer.communities["S01"], dataset.communities["S01"])


def test_community_schema(dataset):
    assert list(dataset.communities) == ["S01", "S02", "S03"]
    first_local_midnight = pd.Timestamp(START).tz_localize(synthetic_data.LOCAL_TIMEZONE).tz_convert("UTC")
    for frame in dataset.communities.values():
        assert list(frame.columns) == synthetic_data.COMMUNITY_COLUMNS
        assert str(frame["time"].dtype) == "datetime64[ns, UTC]"
        assert frame[synthetic_data.CONSUMPTION_COLUMN].dtype == np.float64
        assert frame[synthetic_data.GENERATION_COLUMN].dtype == np.float64
        assert frame[synthetic_data.METERING_POINTS_COLUMN].dtype == np.int64
        times = pd.DatetimeIndex(frame["time"])
        assert times.is_monotonic_increasing and times.is_unique
        assert (times.minute % 15 == 0).all() and (times.second == 0).all()
        assert times[0] == first_local_midnight
        assert frame.drop(columns="time").notna().all().all()


def test_energy_and_counts_are_non_negative(dataset):
    for frame in dataset.communities.values():
        assert (frame[synthetic_data.CONSUMPTION_COLUMN] > 0).all()
        assert (frame[synthetic_data.GENERATION_COLUMN] >= 0).all()
        assert (frame[synthetic_data.METERING_POINTS_COLUMN] > 0).all()
    for frame in [*dataset.analysis_weather.values(), *dataset.forecast_tier.values()]:
        assert (frame["grad"] >= 0).all()


def test_generation_is_zero_at_night_except_the_night_generation_community(dataset):
    for code, frame in dataset.communities.items():
        night = frame[np.isin(local_hours(frame["time"]), NIGHT_LOCAL_HOURS)][synthetic_data.GENERATION_COLUMN]
        if code == "S03":
            assert (night > 0).all()
        else:
            assert (night == 0).all()
            assert frame[synthetic_data.GENERATION_COLUMN].max() > 0


def test_generation_follows_radiation(dataset):
    for code, frame in dataset.communities.items():
        hourly = hourly_by_min_count_rule(frame)
        latitude, longitude = synthetic_data.placeholder_coordinate(int(code[1:]) - 1)
        weather = dataset.analysis_weather[(latitude, longitude)].set_index("time")
        paired = hourly.join(weather["grad"]).dropna()
        assert paired["generation"].corr(paired["grad"]) > 0.8


def test_metering_points_only_grow_and_step(dataset):
    for frame in dataset.communities.values():
        steps = np.diff(frame[synthetic_data.METERING_POINTS_COLUMN].to_numpy())
        assert (steps >= 0).all() and (steps > 0).sum() >= 1


def test_missing_quarter_hours_are_absent_rows_and_null_hours(dataset):
    span = synthetic_data.local_day_span(START, END, "15min")
    for code, frame in dataset.communities.items():
        dropped = dataset.dropped_quarter_hours[code]
        assert len(dropped) == 7
        assert len(span) - len(frame) == 7
        assert not pd.DatetimeIndex(frame["time"]).isin(dropped).any()
        hourly = hourly_by_min_count_rule(frame)
        null_hours = hourly.index[hourly["consumption"].isna()]
        assert set(null_hours) == set(dropped.floor("h"))
        assert len(null_hours) == 4
        assert hourly["generation"].isna().sum() == 4


def test_no_missing_quarter_hours_when_none_configured():
    complete = synthetic_data.generate_synthetic_dataset(n_communities=1, start=START, end="2024-01-31", seed=7,
                                                         missing_quarter_hours=0)
    assert len(complete.communities["S01"]) == len(synthetic_data.local_day_span(START, "2024-01-31", "15min"))


def test_sites_carry_placeholder_coordinates_only(dataset):
    sites = dataset.sites
    assert list(sites.columns) == synthetic_data.SITE_COLUMNS
    assert sites["community_code"].tolist() == ["S01", "S02", "S03"]
    assert (sites["latitude"] == 0.0).all()
    assert sites["longitude"].tolist() == [0.0, 1.0, 2.0]
    inside_austria = (sites["latitude"].between(*AUSTRIA_LATITUDES) & sites["longitude"].between(*AUSTRIA_LONGITUDES))
    assert not inside_austria.any()


def test_analysis_weather_schema(dataset):
    hours = synthetic_data.local_day_span(START, END, "h")
    for (latitude, longitude), frame in dataset.analysis_weather.items():
        assert list(frame.columns) == synthetic_data.ANALYSIS_WEATHER_COLUMNS
        assert str(frame["time"].dtype) == "datetime64[ns, UTC]"
        assert pd.DatetimeIndex(frame["time"]).equals(hours)
        assert (frame["lat"] == latitude).all() and (frame["lon"] == longitude).all()
        assert frame[["grad", "temp"]].notna().all().all()
        assert frame["temp"].between(-40, 45).all() and frame["grad"].max() < 1100
        night = frame[np.isin(local_hours(frame["time"]), NIGHT_LOCAL_HOURS)]
        assert (night["grad"] == 0).all()


def test_forecast_tier_structure(dataset):
    for frame in dataset.forecast_tier.values():
        assert list(frame.columns) == synthetic_data.FORECAST_TIER_COLUMNS
        for column in ("time", "issue_time", "run_time"):
            assert str(frame[column].dtype) == "datetime64[ns, UTC]"
        assert frame["lead_hours"].dtype == np.float64
        issue_local = pd.DatetimeIndex(frame["issue_time"]).tz_convert(synthetic_data.LOCAL_TIMEZONE)
        assert (issue_local.hour == synthetic_data.FORECAST_ISSUE_LOCAL_HOUR).all()
        assert (pd.DatetimeIndex(frame["run_time"]).hour == synthetic_data.FORECAST_RUN_HOUR_UTC).all()
        assert ((frame["time"] - frame["run_time"]).dt.total_seconds() / 3600 == frame["lead_hours"]).all()
        per_issue = frame.groupby("issue_time")
        assert (per_issue.size() == synthetic_data.FORECAST_N_LEADS).all()
        assert per_issue["time"].apply(lambda times: times.is_monotonic_increasing and times.is_unique).all()
        assert frame["issue_time"].is_monotonic_increasing
        assert issue_local.normalize().unique().size == frame["issue_time"].nunique()


def test_forecast_covers_lead_days_two_and_three_of_every_origin(dataset):
    frame = next(iter(dataset.forecast_tier.values()))
    frames = {issue: group.set_index("time") for issue, group in frame.groupby("issue_time")}
    for issue, group in frames.items():
        issue_day = issue.tz_convert(synthetic_data.LOCAL_TIMEZONE).normalize()
        needed = pd.date_range(issue_day, issue_day + pd.Timedelta(days=2), freq="h", inclusive="left").tz_convert("UTC")
        assert needed.isin(group.index).all(), issue


def test_forecast_is_analysis_plus_error_growing_with_lead(dataset):
    key = next(iter(dataset.forecast_tier))
    paired = dataset.forecast_tier[key].merge(dataset.analysis_weather[key][["time", "temp", "grad"]], on="time",
                                              suffixes=("", "_analysis"))
    absolute_error = (paired["temp"] - paired["temp_analysis"]).abs().groupby(paired["lead_hours"]).mean()
    assert absolute_error.iloc[-10:].mean() > absolute_error.iloc[:10].mean() > 0
    night = np.isin(local_hours(paired["time"]), NIGHT_LOCAL_HOURS)
    assert (paired.loc[night, "grad"] == 0).all() and (paired.loc[night, "grad_analysis"] == 0).all()


def test_entrypoint_writes_the_public_layout(tmp_path):
    out_dir = tmp_path / "synthetic"
    assert make_synthetic_data.main(["--output_dir", str(out_dir), "--n_communities", "2", "--start", START,
                                     "--end", "2024-02-15", "--seed", "3"]) == 0
    assert sorted(path.name for path in (out_dir / "communities").iterdir()) == ["community_S01.parquet",
                                                                                 "community_S02.parquet"]
    assert sorted(path.name for path in (out_dir / "inca").iterdir()) == ["inca_0.0000_0.0000.parquet",
                                                                          "inca_0.0000_1.0000.parquet"]
    assert sorted(path.name for path in (out_dir / "aifs_tier").iterdir()) == ["aifs_tier_0.0000_0.0000.parquet",
                                                                               "aifs_tier_0.0000_1.0000.parquet"]
    sites = pd.read_csv(out_dir / "sites.csv")
    assert list(sites.columns) == synthetic_data.SITE_COLUMNS
    community = pd.read_parquet(out_dir / "communities" / "community_S01.parquet")
    assert list(community.columns) == synthetic_data.COMMUNITY_COLUMNS
    assert str(community["time"].dtype) == "datetime64[ns, UTC]"
    manifest = json.loads((out_dir / "synthetic_manifest.json").read_text())
    assert manifest["arguments"]["seed"] == 3
    assert set(manifest["files"]) == {str(path.relative_to(out_dir)) for path in out_dir.rglob("*")
                                      if path.is_file() and path.name != "synthetic_manifest.json"}
    for name, record in manifest["files"].items():
        assert record["sha256"] == synthetic_data.file_sha256(out_dir / name)


def test_written_files_are_byte_identical_for_the_same_seed(tmp_path):
    arguments = ["--n_communities", "1", "--start", START, "--end", "2024-01-20", "--seed", "5"]
    make_synthetic_data.main(["--output_dir", str(tmp_path / "a"), *arguments])
    make_synthetic_data.main(["--output_dir", str(tmp_path / "b"), *arguments])
    first = json.loads((tmp_path / "a" / "synthetic_manifest.json").read_text())["files"]
    second = json.loads((tmp_path / "b" / "synthetic_manifest.json").read_text())["files"]
    assert first == second


@pytest.fixture
def written_data_root(dataset, tmp_path):
    synthetic_data.write_synthetic_dataset(dataset, tmp_path)
    data_loading.set_data_root(tmp_path)
    yield tmp_path
    data_loading.set_data_root(None)


def test_loader_reads_the_synthetic_inputs(dataset, written_data_root):
    for community_id, code in enumerate(dataset.communities, start=1):
        assert data_loading.community_code(community_id) == code
        hourly = data_loading.load_community_hourly(community_id)
        expected = hourly_by_min_count_rule(dataset.communities[code])
        assert list(hourly.columns) == ["time", "consumption", "generation", "reporting_count"]
        assert hourly["consumption"].isna().sum() == 4
        np.testing.assert_allclose(hourly.set_index("time")["consumption"].to_numpy(),
                                   expected["consumption"].reindex(hourly["time"]).to_numpy())

        weather = data_loading.load_analysis_weather(community_id)
        assert not weather["weather_repaired"].any()
        frame = data_loading.build_modelling_frame(hourly, weather, synthetic_data.LOCAL_TIMEZONE)
        assert {"total_consumption", "total_production", "temp", "grad", "time_utc"} <= set(frame.columns)

        frames = data_loading.load_forecast_tier(community_id, "aifs")
        origin = pd.Timestamp("2024-03-30").tz_localize(synthetic_data.LOCAL_TIMEZONE).tz_convert("UTC")
        issue = (pd.Timestamp("2024-03-31") + pd.Timedelta(hours=3)).tz_localize(
            synthetic_data.LOCAL_TIMEZONE).tz_convert("UTC")
        spliced = pd.date_range(origin + pd.Timedelta(hours=24), periods=48, freq="h")
        assert masks.forecast_covers(frames.get(issue), spliced, ["temp", "grad"])
