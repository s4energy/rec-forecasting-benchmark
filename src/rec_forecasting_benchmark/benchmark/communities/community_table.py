"""Descriptive table of the admitted communities: one row per community, whole local days only.

Reads local parquet and CSV files only (`rec_forecasting_benchmark.benchmark.run.data_loading`). A day is a
Europe/Vienna calendar date; it is whole when every hour of that date (24, or 23 and 25 on the
daylight saving switch days) is present with both targets non-null. Days with any null or missing
hour are excluded from every daily mean and ratio, and counted in `complete_days`. Meter counts are
the exception: they use every hour of the period with a reported count. There is no holiday
calendar, so public holidays count as the weekday they fall on.
"""

import hashlib
import json
import logging
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.communities.community_profile import TIMEZONE, describe_period, history_group

LOGGER = logging.getLogger("benchmark.communities.community_table")

WINTER_MONTHS = (12, 1, 2)
SUMMER_MONTHS = (6, 7, 8)
REPOSITORY_DIRECTORY = pathlib.Path(__file__).resolve().parent
NUMERIC_COLUMNS = [
    "reporting_meters_median", "reporting_meters_first_month_mean", "reporting_meters_last_month_mean",
    "reporting_meters_growth", "consumption_kwh_total_complete_days", "generation_kwh_total_complete_days",
    "consumption_daily_kwh_mean", "consumption_daily_kwh_per_meter_mean", "generation_daily_kwh_mean",
    "generation_to_consumption_ratio", "consumption_winter_to_summer_ratio", "generation_summer_to_winter_ratio",
    "consumption_per_meter_winter_to_summer_ratio", "generation_per_meter_summer_to_winter_ratio",
    "consumption_weekend_to_weekday_ratio", "night_producing_generation_share", "night_generation_share", "complete_days",
]
SUMMED_COLUMNS = ("consumption_kwh_total_complete_days", "generation_kwh_total_complete_days")
EARTH_RADIUS_KM = 6371.0
TABLE_COLUMNS = ["community_code", "community_id", "history_group", "data_start", "generation_stratum", "weather_block",
                 *NUMERIC_COLUMNS]


class DirtyWorkingTreeError(RuntimeError):
    """The results would carry a commit hash that does not describe the code that produced them"""


def local_daily_frame(hourly: pd.DataFrame, describe_start: str, describe_end: str) -> pd.DataFrame:
    """One row per local date of the period: consumption and generation kWh, mean meters, `complete`"""
    start, end = describe_period(describe_start, describe_end)
    frame = hourly.set_index("time").sort_index()
    frame = frame[(frame.index >= start) & (frame.index < end)]
    if frame.empty:
        raise ValueError(f"no hourly data between {start} and {end}")
    frame = frame.reindex(pd.date_range(start, end - pd.Timedelta(hours=1), freq="h"))
    local_date = pd.DatetimeIndex(frame.index.tz_convert(TIMEZONE).tz_localize(None)).normalize()
    both_present = (frame["consumption"].notna() & frame["generation"].notna()).astype(int)
    grouped = frame.groupby(local_date)
    daily = pd.DataFrame({
        "consumption": grouped["consumption"].sum(min_count=1),
        "generation": grouped["generation"].sum(min_count=1),
        "meters": grouped["reporting_count"].mean(),
        "hours_present": both_present.groupby(local_date).sum(),
        "hours_in_day": grouped.size(),
    })
    daily["complete"] = daily["hours_present"] == daily["hours_in_day"]
    return daily


def mean_over_months(daily: pd.Series, months: tuple[int, ...]) -> float:
    """Mean of a daily series over the days of the given calendar months; NaN when there is none"""
    selected = daily[daily.index.month.isin(months)]
    return float(selected.mean()) if len(selected) else float("nan")


def ratio_or_nan(numerator: float, denominator: float) -> float:
    """`numerator / denominator`, NaN for a zero or non-finite denominator"""
    return float(numerator / denominator) if denominator and np.isfinite(denominator) else float("nan")


def describe_community_row(hourly: pd.DataFrame, describe_start: str, describe_end: str) -> dict:
    """The numeric table columns of one community from its hourly frame (time, consumption, generation,
    reporting_count)"""
    daily = local_daily_frame(hourly, describe_start, describe_end)
    whole = daily[daily["complete"]]
    meters = daily["meters"].dropna()
    first_month, last_month = daily.index[0].to_period("M"), daily.index[-1].to_period("M")
    meters_months = meters.index.to_period("M")
    is_weekend = whole.index.dayofweek >= 5
    consumption_mean = float(whole["consumption"].mean())
    consumption_winter = mean_over_months(whole["consumption"], WINTER_MONTHS)
    consumption_summer = mean_over_months(whole["consumption"], SUMMER_MONTHS)
    generation_winter = mean_over_months(whole["generation"], WINTER_MONTHS)
    generation_summer = mean_over_months(whole["generation"], SUMMER_MONTHS)
    consumption_per_meter = whole["consumption"] / whole["meters"]
    generation_per_meter = whole["generation"] / whole["meters"]
    return {
        "reporting_meters_median": float(meters.median()),
        "reporting_meters_first_month_mean": float(meters[meters_months == first_month].mean()),
        "reporting_meters_last_month_mean": float(meters[meters_months == last_month].mean()),
        "reporting_meters_growth": ratio_or_nan(float(meters[meters_months == last_month].mean()),
                                                float(meters[meters_months == first_month].mean())) - 1,
        "consumption_kwh_total_complete_days": float(whole["consumption"].sum()),
        "generation_kwh_total_complete_days": float(whole["generation"].sum()),
        "consumption_daily_kwh_mean": consumption_mean,
        "consumption_daily_kwh_per_meter_mean": ratio_or_nan(consumption_mean, float(whole["meters"].mean())),
        "generation_daily_kwh_mean": float(whole["generation"].mean()),
        "generation_to_consumption_ratio": ratio_or_nan(whole["generation"].sum(), whole["consumption"].sum()),
        "consumption_winter_to_summer_ratio": ratio_or_nan(consumption_winter, consumption_summer),
        "generation_summer_to_winter_ratio": ratio_or_nan(generation_summer, generation_winter),
        "consumption_per_meter_winter_to_summer_ratio": ratio_or_nan(
            mean_over_months(consumption_per_meter, WINTER_MONTHS), mean_over_months(consumption_per_meter, SUMMER_MONTHS)),
        "generation_per_meter_summer_to_winter_ratio": ratio_or_nan(
            mean_over_months(generation_per_meter, SUMMER_MONTHS), mean_over_months(generation_per_meter, WINTER_MONTHS)),
        "consumption_weekend_to_weekday_ratio": ratio_or_nan(
            float(whole.loc[is_weekend, "consumption"].mean()), float(whole.loc[~is_weekend, "consumption"].mean())),
        "complete_days": int(len(whole)),
    }


def read_admitted_communities(admitted_csv: str, strata_csv: str, code_map_csv: str,
                              long_history_min_months: float = 6) -> pd.DataFrame:
    """Communities admitted for both targets with code, history group, stratum and the night generation shares

    `strata_csv` is the table `build_admitted_communities.py` writes (community_id, night_producing_generation_share,
    generation_stratum). Two night shares enter the table: `night_producing_generation_share` from `strata_csv` (the
    input of the stratum, docs/data_schema.md, section Night-producing generation share) and `night_generation_share`
    from `admitted_csv`, the share of the community's generation in local hours 23-02 that
    `build_admitted_communities.py` computes from the community aggregate; neither is recomputed here. The paper's
    own table took `night_generation_share` from the per-metering-point data, which this repository does not
    include, so that column can differ slightly.
    """
    admitted = pd.read_csv(admitted_csv)
    admitted = admitted[admitted.admitted_consumption & admitted.admitted_generation]
    admitted = admitted[["community_id", "start", "months_before_window", "weather_block", "night_generation_share"]]
    strata = pd.read_csv(strata_csv, usecols=["community_id", "generation_stratum", "night_producing_generation_share"])
    codes = pd.read_csv(code_map_csv, usecols=["community_id", "community_code", "lat", "lon"])
    merged = admitted.merge(strata, on="community_id", how="left", validate="one_to_one").merge(
        codes, on="community_id", how="left", validate="one_to_one")
    unmatched = merged[merged["generation_stratum"].isna() | merged["community_code"].isna()]
    if len(unmatched):
        raise ValueError(f"communities {sorted(unmatched.community_id)} lack a strata row or a community code")
    merged["history_group"] = [history_group(months, long_history_min_months) for months in merged.months_before_window]
    merged = merged.rename(columns={"start": "data_start"})
    return merged.sort_values("community_code").reset_index(drop=True)


def build_community_table(communities: pd.DataFrame, load_hourly, describe_start: str, describe_end: str) -> pd.DataFrame:
    """One row per community (`read_admitted_communities` output) with the numeric columns of
    `describe_community_row` over [describe_start, describe_end]; `load_hourly(community_id)` returns the hourly
    frame. Columns `TABLE_COLUMNS`, sorted by community code."""
    rows = []
    for community in communities.itertuples():
        numeric = describe_community_row(load_hourly(int(community.community_id)), describe_start, describe_end)
        rows.append({
            "community_code": community.community_code, "community_id": int(community.community_id),
            "history_group": community.history_group, "data_start": community.data_start,
            "generation_stratum": community.generation_stratum, "weather_block": community.weather_block,
            "night_producing_generation_share": community.night_producing_generation_share,
            "night_generation_share": community.night_generation_share,
            **numeric,
        })
        LOGGER.info("%s: %d whole days", community.community_code, numeric["complete_days"])
    return pd.DataFrame(rows)[TABLE_COLUMNS].sort_values("community_code").reset_index(drop=True)


def maximum_pairwise_distance_km(latitudes, longitudes) -> float:
    """Largest great-circle (haversine) distance between any two of the points"""
    latitude = np.radians(np.asarray(latitudes, dtype=float))[:, None]
    longitude = np.radians(np.asarray(longitudes, dtype=float))[:, None]
    half_chord = (np.sin((latitude - latitude.T) / 2) ** 2
                  + np.cos(latitude) * np.cos(latitude.T) * np.sin((longitude - longitude.T) / 2) ** 2)
    return float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(half_chord)).max())


def summarise_table(table: pd.DataFrame, site_coordinates: pd.DataFrame | None = None) -> pd.DataFrame:
    """Minimum, median, maximum per numeric column (plus the total of the energy sums), the community count per
    stratum and history group, the same statistics within each group, and the largest distance between two sites"""
    rows = [{"item": column, "minimum": table[column].min(), "median": table[column].median(),
             "maximum": table[column].max(), "count": int(table[column].notna().sum()),
             "total": table[column].sum() if column in SUMMED_COLUMNS else np.nan}
            for column in NUMERIC_COLUMNS]
    if site_coordinates is not None:
        distinct = site_coordinates[["lat", "lon"]].drop_duplicates()
        rows.append({"item": "maximum_pairwise_site_distance_km", "minimum": np.nan, "median": np.nan,
                     "maximum": maximum_pairwise_distance_km(distinct.lat, distinct.lon), "count": len(distinct)})
    for column in ("generation_stratum", "history_group"):
        for value, count in table[column].value_counts().sort_index().items():
            rows.append({"item": f"{column}={value}", "minimum": np.nan, "median": np.nan, "maximum": np.nan,
                         "count": int(count)})
    for group_column in ("generation_stratum", "history_group"):
        for group_value, members in table.groupby(group_column):
            for column in NUMERIC_COLUMNS:
                rows.append({"item": f"{column}|{group_column}={group_value}", "minimum": members[column].min(),
                             "median": members[column].median(), "maximum": members[column].max(),
                             "count": int(members[column].notna().sum())})
    return pd.DataFrame(rows)


def git_output(repository_directory: pathlib.Path, *arguments: str) -> str | None:
    """Output of a git command in `repository_directory`; None outside a git checkout or without git"""
    try:
        return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True,
                              cwd=repository_directory).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def file_sha256(path: pathlib.Path) -> str:
    """Hex sha256 of a file, read in 1 MiB blocks"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_table_outputs(table: pd.DataFrame, out_dir: pathlib.Path, input_paths: list[pathlib.Path],
                        describe_start: str, describe_end: str, allow_dirty: bool = False,
                        repository_directory: pathlib.Path = REPOSITORY_DIRECTORY, argv: list[str] | None = None,
                        site_coordinates: pd.DataFrame | None = None) -> dict:
    """Writes the CSV, the summary and `provenance.json`; raises before writing on a dirty git tree.

    The provenance is written here and nowhere else, so no table exists without it. `allow_dirty`
    lets a dirty tree through and is recorded as such. Outside a git checkout (an archive or ZIP copy of the
    repository) `git_checkout` is False and `git_commit` and `git_dirty` are None.
    """
    git_commit = git_output(repository_directory, "rev-parse", "HEAD")
    status = git_output(repository_directory, "status", "--porcelain") if git_commit is not None else None
    git_dirty = None if status is None else bool(status)
    if git_dirty and not allow_dirty:
        raise DirtyWorkingTreeError(f"git tree of {repository_directory} is dirty; commit or pass allow_dirty")
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "community_table.csv", index=False)
    summarise_table(table, site_coordinates).to_csv(out_dir / "community_table_summary.csv", index=False)
    provenance = {
        "git_checkout": git_commit is not None, "git_commit": git_commit, "git_dirty": git_dirty,
        "allow_dirty": allow_dirty,
        "argv": sys.argv if argv is None else argv,
        "describe_start": describe_start, "describe_end": describe_end, "timezone": TIMEZONE,
        "input_sha256": {str(path): file_sha256(pathlib.Path(path)) for path in input_paths},
        "row_count": int(len(table)),
        "outputs": ["community_table.csv", "community_table_summary.csv"],
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return provenance
