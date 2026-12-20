"""Community table: whole local days, season and weekend ratios, CSV outputs only, provenance on a dirty tree."""

import json
import pathlib
import subprocess

import numpy as np
import pandas as pd
import pytest

from rec_forecasting_benchmark.benchmark.communities import community_profile, community_table

DESCRIBE_START = "2025-06-04"
DESCRIBE_END = "2026-08-28"
TIMEZONE = community_profile.TIMEZONE
SPRING_FORWARD_DATE = pd.Timestamp("2026-03-29")
FALL_BACK_DATE = pd.Timestamp("2025-10-26")


def hourly_from_daily_totals(consumption_of_date, generation_of_date=lambda date: 1.0, meters=10.0,
                             start=DESCRIBE_START, end=DESCRIBE_END):
    """Every local day's total spread evenly over its own hours, so a 23 or 25 hour day keeps its total"""
    period_start, period_end = community_profile.describe_period(start, end)
    times = pd.date_range(period_start, period_end - pd.Timedelta(hours=1), freq="h")
    local = times.tz_convert(TIMEZONE)
    dates = pd.DatetimeIndex(local.tz_localize(None)).normalize()
    hours_in_date = pd.Series(1, index=dates).groupby(level=0).transform("sum").to_numpy()
    return pd.DataFrame({
        "time": times,
        "consumption": np.array([consumption_of_date(date) for date in dates]) / hours_in_date,
        "generation": np.array([generation_of_date(date) for date in dates]) / hours_in_date,
        "reporting_count": meters,
    })


def test_winter_and_summer_ratios_from_constructed_seasons():
    def consumption(date):
        return 200.0 if date.month in (12, 1, 2) else 100.0 if date.month in (6, 7, 8) else 150.0
    def generation(date):
        return 30.0 if date.month in (6, 7, 8) else 10.0 if date.month in (12, 1, 2) else 20.0
    row = community_table.describe_community_row(hourly_from_daily_totals(consumption, generation),
                                                 DESCRIBE_START, DESCRIBE_END)
    assert row["consumption_winter_to_summer_ratio"] == pytest.approx(2.0)
    assert row["generation_summer_to_winter_ratio"] == pytest.approx(3.0)


def test_per_meter_seasonal_ratio_removes_meter_growth():
    def consumption(date):
        return 200.0 if date.month in (12, 1, 2) else 100.0 if date.month in (6, 7, 8) else 150.0
    hourly = hourly_from_daily_totals(consumption, generation_of_date=lambda date: 10.0 if date.month in (12, 1, 2) else 30.0)
    local_month = hourly.time.dt.tz_convert(TIMEZONE).dt.month
    hourly["reporting_count"] = np.where(local_month.isin([12, 1, 2]), 40.0, np.where(local_month.isin([6, 7, 8]), 10.0, 20.0))
    row = community_table.describe_community_row(hourly, DESCRIBE_START, DESCRIBE_END)
    assert row["consumption_winter_to_summer_ratio"] == pytest.approx(2.0)
    assert row["consumption_per_meter_winter_to_summer_ratio"] == pytest.approx(2.0 * 10.0 / 40.0)
    assert row["generation_summer_to_winter_ratio"] == pytest.approx(3.0)
    assert row["generation_per_meter_summer_to_winter_ratio"] == pytest.approx(3.0 * 40.0 / 10.0)


def test_weekend_to_weekday_ratio_on_local_dates():
    row = community_table.describe_community_row(
        hourly_from_daily_totals(lambda date: 300.0 if date.dayofweek >= 5 else 100.0), DESCRIBE_START, DESCRIBE_END)
    assert row["consumption_weekend_to_weekday_ratio"] == pytest.approx(3.0)


def test_local_date_follows_vienna_not_utc():
    daily = community_table.local_daily_frame(hourly_from_daily_totals(lambda date: 100.0), DESCRIBE_START, DESCRIBE_END)
    assert daily.index[0] == pd.Timestamp(DESCRIBE_START) and daily.index[-1] == pd.Timestamp(DESCRIBE_END)
    assert len(daily) == (pd.Timestamp(DESCRIBE_END) - pd.Timestamp(DESCRIBE_START)).days + 1


def test_switch_days_with_23_and_25_hours_are_whole_when_all_their_hours_exist():
    hourly = hourly_from_daily_totals(lambda date: 100.0)
    daily = community_table.local_daily_frame(hourly, DESCRIBE_START, DESCRIBE_END)
    assert daily.loc[SPRING_FORWARD_DATE, "hours_in_day"] == 23
    assert daily.loc[FALL_BACK_DATE, "hours_in_day"] == 25
    assert daily["complete"].all()
    row = community_table.describe_community_row(hourly, DESCRIBE_START, DESCRIBE_END)
    assert row["complete_days"] == len(daily)
    assert row["consumption_daily_kwh_mean"] == pytest.approx(100.0)


def test_switch_day_missing_one_hour_is_not_whole():
    hourly = hourly_from_daily_totals(lambda date: 100.0)
    local_date = pd.DatetimeIndex(hourly.time.dt.tz_convert(TIMEZONE).dt.tz_localize(None)).normalize()
    last_hour_of_short_day = hourly.index[local_date == SPRING_FORWARD_DATE][-1]
    daily = community_table.local_daily_frame(hourly.drop(index=last_hour_of_short_day), DESCRIBE_START, DESCRIBE_END)
    assert not daily.loc[SPRING_FORWARD_DATE, "complete"]
    assert daily["complete"].sum() == len(daily) - 1


def test_day_with_a_null_hour_in_either_target_leaves_every_mean():
    hourly = hourly_from_daily_totals(lambda date: 100.0)
    local_date = pd.DatetimeIndex(hourly.time.dt.tz_convert(TIMEZONE).dt.tz_localize(None)).normalize()
    hourly.loc[np.flatnonzero(local_date == pd.Timestamp("2025-07-01"))[0], "consumption"] = np.nan
    hourly.loc[np.flatnonzero(local_date == pd.Timestamp("2025-07-02"))[5], "generation"] = np.nan
    hourly.loc[local_date == pd.Timestamp("2025-07-02"), "consumption"] = 1e6
    row = community_table.describe_community_row(hourly, DESCRIBE_START, DESCRIBE_END)
    total_days = (pd.Timestamp(DESCRIBE_END) - pd.Timestamp(DESCRIBE_START)).days + 1
    assert row["complete_days"] == total_days - 2
    assert row["consumption_daily_kwh_mean"] == pytest.approx(100.0)


def test_meters_in_first_and_last_local_month():
    hourly = hourly_from_daily_totals(lambda date: 100.0)
    local = hourly.time.dt.tz_convert(TIMEZONE)
    hourly["reporting_count"] = np.where(local.dt.to_period("M").astype(str) == "2025-06", 50.0,
                                         np.where(local.dt.to_period("M").astype(str) == "2026-08", 90.0, 70.0))
    row = community_table.describe_community_row(hourly, DESCRIBE_START, DESCRIBE_END)
    assert row["reporting_meters_first_month_mean"] == 50.0
    assert row["reporting_meters_last_month_mean"] == 90.0
    assert row["reporting_meters_median"] == 70.0
    assert row["consumption_daily_kwh_per_meter_mean"] == pytest.approx(100.0 / hourly["reporting_count"].mean(), rel=0.01)


def example_table():
    rows = []
    for community_id, code, stratum in [(417, "S02", "pv"), (23, "S01", "mixed")]:
        rows.append({"community_code": code, "community_id": community_id, "history_group": "long",
                     "data_start": "2024-12-01",
                     "generation_stratum": stratum, "weather_block": 5,
                     **{column: 1.2345 for column in community_table.NUMERIC_COLUMNS}})
    return pd.DataFrame(rows)[community_table.TABLE_COLUMNS]


def init_repository(path: pathlib.Path):
    def run(*arguments):
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *arguments],
                       cwd=path, check=True, capture_output=True)
    run("init", "-q")
    (path / "tracked.txt").write_text("a")
    run("add", "tracked.txt")
    run("commit", "-q", "-m", "initial")


def write_outputs(tmp_path, repository, allow_dirty):
    inputs = tmp_path / "input.csv"
    inputs.write_text("a,b\n1,2\n")
    return community_table.write_table_outputs(
        example_table(), tmp_path / "out", [inputs], DESCRIBE_START, DESCRIBE_END, allow_dirty=allow_dirty,
        repository_directory=repository, argv=["build_community_table.py"])


def test_provenance_refuses_a_dirty_tree_and_writes_nothing(tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    init_repository(repository)
    (repository / "tracked.txt").write_text("changed")
    with pytest.raises(community_table.DirtyWorkingTreeError):
        write_outputs(tmp_path, repository, allow_dirty=False)
    assert not (tmp_path / "out").exists()


def test_provenance_records_a_clean_tree_and_the_dirty_flag_when_allowed(tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    init_repository(repository)
    clean = write_outputs(tmp_path, repository, allow_dirty=False)
    assert clean["git_dirty"] is False and clean["allow_dirty"] is False and clean["row_count"] == 2
    assert len(clean["git_commit"]) == 40 and len(list(clean["input_sha256"].values())[0]) == 64
    stored = json.loads((tmp_path / "out" / "provenance.json").read_text())
    assert stored["describe_start"] == DESCRIBE_START and stored["argv"] == ["build_community_table.py"]
    written = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert written == ["community_table.csv", "community_table_summary.csv", "provenance.json"]
    assert stored["outputs"] == ["community_table.csv", "community_table_summary.csv"]
    (repository / "tracked.txt").write_text("changed")
    dirty = write_outputs(tmp_path, repository, allow_dirty=True)
    assert dirty["git_dirty"] is True and dirty["allow_dirty"] is True


def test_provenance_outside_a_git_checkout_records_no_commit_and_writes_the_table(tmp_path, monkeypatch):
    plain = tmp_path / "archive_copy"
    plain.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    provenance = write_outputs(tmp_path, plain, allow_dirty=False)
    assert provenance["git_checkout"] is False
    assert provenance["git_commit"] is None and provenance["git_dirty"] is None
    written = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert written == ["community_table.csv", "community_table_summary.csv", "provenance.json"]


def test_summary_has_min_median_max_and_group_counts():
    summary = community_table.summarise_table(example_table()).set_index("item")
    assert summary.loc["complete_days", "median"] == pytest.approx(1.2345)
    assert summary.loc["generation_stratum=pv", "count"] == 1
    assert summary.loc["history_group=long", "count"] == 2


def test_summary_has_min_median_max_within_each_stratum_and_history_group():
    table = pd.concat([example_table()] * 2, ignore_index=True)
    table["history_group"] = ["long", "long", "short", "short"]
    for offset, column in enumerate(community_table.NUMERIC_COLUMNS):
        table[column] = [1.0 + offset, 2.0 + offset, 7.0 + offset, np.nan]
    summary = community_table.summarise_table(table).set_index("item")
    assert summary.loc["complete_days|history_group=short", "count"] == 1
    for group_column in ("generation_stratum", "history_group"):
        for group_value, members in table.groupby(group_column):
            for column in community_table.NUMERIC_COLUMNS:
                row = summary.loc[f"{column}|{group_column}={group_value}"]
                assert row["median"] == pytest.approx(members[column].median(), nan_ok=True)
                assert row["minimum"] == pytest.approx(members[column].min(), nan_ok=True)
                assert row["count"] == members[column].notna().sum()


def test_maximum_pairwise_distance_matches_one_degree_of_latitude_and_ignores_duplicates():
    distance = community_table.maximum_pairwise_distance_km([0.0, 1.0, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0])
    assert distance == pytest.approx(community_table.EARTH_RADIUS_KM * np.pi / 180, rel=1e-9)
    coordinates = pd.DataFrame({"lat": [0.0, 0.0, 1.0], "lon": [0.0, 0.0, 0.0]})
    row = community_table.summarise_table(example_table(), coordinates).set_index("item").loc[
        "maximum_pairwise_site_distance_km"]
    assert row["count"] == 2 and row["maximum"] == pytest.approx(distance)


def test_energy_totals_cover_whole_days_only_and_growth_compares_first_and_last_month():
    meters = lambda date: 10.0 if date < pd.Timestamp("2025-07-01") else 15.0
    hourly = hourly_from_daily_totals(lambda date: 24.0, lambda date: 12.0, meters=10.0)
    hourly["reporting_count"] = [meters(time.tz_convert(TIMEZONE).tz_localize(None).normalize())
                                 for time in hourly["time"]]
    hourly.loc[5, "generation"] = np.nan
    row = community_table.describe_community_row(hourly, DESCRIBE_START, DESCRIBE_END)
    assert row["complete_days"] == 450
    assert row["consumption_kwh_total_complete_days"] == pytest.approx(24.0 * 450)
    assert row["generation_kwh_total_complete_days"] == pytest.approx(12.0 * 450)
    assert row["reporting_meters_growth"] == pytest.approx(0.5)
    summary = community_table.summarise_table(example_table()).set_index("item")
    assert summary.loc["consumption_kwh_total_complete_days", "total"] == pytest.approx(2 * 1.2345)
    assert np.isnan(summary.loc["generation_to_consumption_ratio", "total"])
