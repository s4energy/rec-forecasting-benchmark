"""Loaders of the benchmark: community targets, analysis weather, the forecast tier.

The community targets follow the convention of `build_admitted_communities.py`: an hourly target is
the sum of its four quarter hours and null unless all four exist, the reporting count is the mean
over the quarter hours that exist. Weather is the INCA analysis at the community's configured
coordinate; the forecast tier is one file per coordinate keyed by issue time.

The files are read from a data root in the layout of `docs/data_schema.md`. The root is never fixed at
import time: `set_data_root`, else the `BENCHMARK_DATA_ROOT` environment variable (entry points also take
`--data_root`, grids a `data_root` key). The internal integer community id used in grids, cell ids and score
tables is the 1-based row position of the community in `sites.csv` (`read_sites`).
"""

import logging
import os
import pathlib

import pandas as pd
import pyarrow.parquet as pq

from rec_forecasting_benchmark.benchmark.run.weather_repair import repair_hourly_weather

LOGGER = logging.getLogger("benchmark.run.data_loading")

DATA_ROOT_ENVIRONMENT_VARIABLE = "BENCHMARK_DATA_ROOT"
COMMUNITIES_DIRECTORY = "communities"
COMMUNITY_FILE_PATTERN = "community_{code}.parquet"
SITES_FILE = "sites.csv"
ANALYSIS_WEATHER_DIRECTORY = "inca"
FORECAST_TIER_DIRECTORY = "aifs_tier"
FORECAST_TIER_FILE_PATTERN = "{tier}_tier_{lat:.4f}_{lon:.4f}.parquet"
TIME_COLUMN = "time"
CONSUMPTION_COLUMN = "consumption_kwh"
GENERATION_COLUMN = "generation_kwh"
METER_COUNT_COLUMN = "metering_points"
SITE_CODE_COLUMN = "community_code"
SITE_LATITUDE_COLUMN = "latitude"
SITE_LONGITUDE_COLUMN = "longitude"
INTERVALS_PER_HOUR = 4
TARGET_COLUMNS = {"consumption": "total_consumption", "generation": "total_production"}

_data_root_override: pathlib.Path | None = None


class DataRootNotSet(RuntimeError):
    """No data root: neither `set_data_root`, the grid's `data_root` nor the environment variable names one"""


def set_data_root(path: str | os.PathLike | None) -> None:
    """Sets the directory every loader reads from (layout: `docs/data_schema.md`); None clears it again.
    A relative path is made absolute against the working directory, so paths under the root resolve once"""
    global _data_root_override
    _data_root_override = None if path is None else pathlib.Path(path).absolute()


def data_root() -> pathlib.Path:
    """The data root as an absolute path, resolved at call time: `set_data_root`, else the `BENCHMARK_DATA_ROOT`
    environment variable"""
    if _data_root_override is not None:
        return _data_root_override
    from_environment = os.environ.get(DATA_ROOT_ENVIRONMENT_VARIABLE)
    if from_environment:
        return pathlib.Path(from_environment).absolute()
    raise DataRootNotSet(f"no data root: pass --data_root, set `data_root` in the grid spec, call set_data_root() "
                         f"or export {DATA_ROOT_ENVIRONMENT_VARIABLE}")


def under_data_root(path: str | os.PathLike) -> pathlib.Path:
    """An absolute path as it is, a relative one resolved against the data root"""
    path = pathlib.Path(path)
    return path if path.is_absolute() else data_root() / path


def sites_csv_path() -> pathlib.Path:
    """Path of `sites.csv` under the current data root."""
    return data_root() / SITES_FILE


def read_sites(sites_csv: pathlib.Path | None = None) -> pd.DataFrame:
    """The sites table: `community_code`, `latitude`, `longitude`, one row per community.

    The internal community id (`community_id` in grids, cell ids and score tables) is the 1-based row position
    in this file, so the id of a community is stable as long as rows are appended and never reordered.
    """
    path = pathlib.Path(sites_csv) if sites_csv is not None else sites_csv_path()
    sites = pd.read_csv(path, usecols=[SITE_CODE_COLUMN, SITE_LATITUDE_COLUMN, SITE_LONGITUDE_COLUMN],
                        dtype={SITE_CODE_COLUMN: str})
    if sites[SITE_CODE_COLUMN].duplicated().any():
        raise ValueError(f"duplicate community codes in {path}")
    sites.insert(0, "community_id", range(1, len(sites) + 1))
    return sites


def community_code(community_id: int, sites_csv: pathlib.Path | None = None) -> str:
    """The `community_code` (file code, e.g. `S01`) of a 1-based `community_id`; KeyError if it has no row."""
    sites = read_sites(sites_csv)
    match = sites[sites.community_id == community_id]
    if match.empty:
        raise KeyError(f"community id {community_id} has no row in the sites table")
    return str(match[SITE_CODE_COLUMN].iloc[0])


def community_ids(sites_csv: pathlib.Path | None = None) -> list[int]:
    """All community ids of the sites table, `1..n` in row order."""
    return [int(community_id) for community_id in read_sites(sites_csv).community_id]


class WeatherColumnsMissing(ValueError):
    """The INCA file lacks a requested weather column: a grid with extended `weather_columns` that still reads
    the two-parameter `inca/` directory"""


def analysis_weather_root(spec: dict) -> pathlib.Path:
    """The grid's analysis weather directory, `analysis_weather_root` when the spec sets it, else `inca/`;
    a relative path is resolved against the data root"""
    return under_data_root(spec.get("analysis_weather_root") or ANALYSIS_WEATHER_DIRECTORY)


def read_weather_file(path: pathlib.Path, weather_columns) -> pd.DataFrame:
    """Reads `time` and the requested weather columns of one weather Parquet file.

    Raises:
        WeatherColumnsMissing: the file lacks a requested column.
    """
    available = pq.read_schema(path).names
    missing = [column for column in weather_columns if column not in available]
    if missing:
        raise WeatherColumnsMissing(f"{path} has no {missing} (columns {available}); set the grid's "
                                    f"analysis_weather_root to a directory that carries them")
    return pd.read_parquet(path, columns=["time", *weather_columns])


def community_file(community_id: int, aggregates_root: pathlib.Path | None = None) -> pathlib.Path:
    """The quarter-hourly file of a community: `<data_root>/communities/community_<code>.parquet`"""
    root = pathlib.Path(aggregates_root) if aggregates_root is not None else data_root() / COMMUNITIES_DIRECTORY
    return root / COMMUNITY_FILE_PATTERN.format(code=community_code(community_id))


def load_community_hourly(community_id: int, aggregates_root: pathlib.Path | None = None) -> pd.DataFrame:
    """Hourly community targets on a gap free UTC hour grid: time, consumption, generation, reporting_count.

    Args:
        community_id: 1-based row of the community in `sites.csv`.
        aggregates_root: directory of the quarter-hourly community files; None reads
            `<data_root>/communities/`.

    Returns:
        One row per UTC hour from the first to the last observed hour: `time` (UTC), `consumption` and
        `generation` in kWh (sum of the four quarter hours, null unless all four exist), `reporting_count`
        (mean meter count of the quarter hours that exist). Hours without any quarter hour are null rows.

    Raises:
        FileNotFoundError: the community file does not exist.
    """
    path = community_file(community_id, aggregates_root)
    if not path.exists():
        raise FileNotFoundError(f"no community data for community id {community_id} at {path}")
    columns = ["time", CONSUMPTION_COLUMN, GENERATION_COLUMN, METER_COUNT_COLUMN]
    quarter_hours = pd.read_parquet(path, columns=columns)
    quarter_hours["time"] = pd.to_datetime(quarter_hours["time"], utc=True)
    quarter_hours = quarter_hours.drop_duplicates("time").sort_values("time").set_index("time")
    for column in columns[1:]:
        quarter_hours[column] = pd.to_numeric(quarter_hours[column], errors="coerce")

    hours = pd.date_range(quarter_hours.index.min().floor("h"), quarter_hours.index.max().floor("h"),
                          freq="h", tz="UTC")
    resampled = quarter_hours.resample("h")
    # min_count=4: an hour is null unless all four quarter hours exist (absent rows are not zeros)
    hourly = pd.DataFrame({
        "consumption": resampled[CONSUMPTION_COLUMN].sum(min_count=INTERVALS_PER_HOUR),
        "generation": resampled[GENERATION_COLUMN].sum(min_count=INTERVALS_PER_HOUR),
        "reporting_count": resampled[METER_COUNT_COLUMN].mean(),
    }).reindex(hours)
    hourly.index.name = "time"
    LOGGER.info("community %s: %d hours, %s to %s", community_id, len(hourly), hours[0], hours[-1])
    return hourly.reset_index()


def load_site_coordinate(community_id: int, community_sites_csv: pathlib.Path | None = None) -> tuple[float, float]:
    """The weather coordinate `(latitude, longitude)` of a community from the sites table."""
    sites = read_sites(community_sites_csv)
    match = sites[sites.community_id == community_id]
    if match.empty:
        raise KeyError(f"community id {community_id} has no row in the sites table")
    return float(match[SITE_LATITUDE_COLUMN].iloc[0]), float(match[SITE_LONGITUDE_COLUMN].iloc[0])


def load_analysis_weather(community_id: int, inca_root: pathlib.Path | None = None,
                          weather_columns: list[str] = ("temp", "grad"),
                          repair: bool = True) -> pd.DataFrame:
    """INCA analysis at the community coordinate: time (UTC), the weather columns, `weather_repaired`.

    The file is `<inca_root>/inca_<lat>_<lon>.parquet` (four decimals); `inca_root` defaults to `inca/` under
    the data root, and a relative root is resolved against the data root. Values are the state at `time`.

    The archive's gaps are filled here and nowhere else, so every arm, tier and seed sees the same
    weather; see `weather_repair`. `repair=False` returns the archive untouched, for callers that cut
    the series before repairing it (`tuning_windows.py`, `find_post_issue_fill_origins.py`) and for tests
    that need to see the holes.
    """
    lat, lon = load_site_coordinate(community_id)
    inca_root = under_data_root(inca_root if inca_root is not None else ANALYSIS_WEATHER_DIRECTORY)
    path = inca_root / f"inca_{lat:.4f}_{lon:.4f}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no analysis weather series for community id {community_id} at {path}")
    weather = read_weather_file(path, weather_columns)
    weather["time"] = pd.to_datetime(weather["time"], utc=True)
    weather = weather.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    if not repair:
        return weather
    repaired, report = repair_hourly_weather(weather, lat, lon)
    LOGGER.info("community %s: weather repair filled %d hours (per column %s), %d still missing",
                community_id, report["repaired_hours"], report["filled"],
                max(report["still_missing"].values(), default=0))
    return repaired


def load_analysis_weather_for_site(site: str, inca_root: pathlib.Path | None = None,
                                   weather_columns: list[str] = ("temp", "grad"),
                                   repair: bool = True) -> pd.DataFrame:
    """`load_analysis_weather` keyed by the "lat,lon" site string the NWP archive uses.

    The tier builder works per coordinate, not per community, and several communities share one.
    Returns the series indexed by UTC time so it can be matched against a forecast frame directly.
    """
    lat, lon = (float(part) for part in str(site).split(","))
    inca_root = under_data_root(inca_root if inca_root is not None else ANALYSIS_WEATHER_DIRECTORY)
    path = inca_root / f"inca_{lat:.4f}_{lon:.4f}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no analysis weather series for site {site} at {path}")
    weather = read_weather_file(path, weather_columns)
    weather["time"] = pd.to_datetime(weather["time"], utc=True)
    weather = weather.drop_duplicates("time").sort_values("time")
    if repair:
        weather, _ = repair_hourly_weather(weather.reset_index(drop=True), lat, lon)
    return weather.set_index("time").sort_index()


def load_forecast_tier(community_id: int, tier: str, tier_root: pathlib.Path | None = None,
                       file_pattern: str = FORECAST_TIER_FILE_PATTERN) -> dict[pd.Timestamp, pd.DataFrame] | None:
    """Forecast frames keyed by issue time, in the layout `nwp_forecast_tier.write_forecast_tier` writes; None when
    the tier is not built.

    Returns:
        `{issue_time (UTC): frame indexed by UTC valid time}` with the tier's columns (`run_time`, `lead_hours`
        and the weather columns), or None when `<tier_root>/<tier>_tier_<lat>_<lon>.parquet` does not exist.
    """
    lat, lon = load_site_coordinate(community_id)
    tier_root = under_data_root(tier_root if tier_root is not None else FORECAST_TIER_DIRECTORY)
    path = tier_root / file_pattern.format(tier=tier, lat=lat, lon=lon)
    if not path.exists():
        LOGGER.warning("community %s: forecast tier '%s' not on disk at %s", community_id, tier, path)
        return None
    table = pd.read_parquet(path)
    table["time"] = pd.to_datetime(table["time"], utc=True)
    table["issue_time"] = pd.to_datetime(table["issue_time"], utc=True)
    frames = {issue: frame.set_index("time").sort_index() for issue, frame in table.groupby("issue_time")}
    LOGGER.info("community %s: tier '%s' has %d issues, %s to %s", community_id, tier, len(frames), min(frames),
                max(frames))
    return frames


def build_modelling_frame(hourly: pd.DataFrame, weather: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Targets and weather on the hours both cover; `time` is local for the calendar features, `time_utc` for output.

    Args:
        hourly: output of `load_community_hourly`.
        weather: analysis weather with a UTC `time` column.
        timezone: time zone of the calendar features (the grid's, Europe/Vienna in the paper).

    Returns:
        One row per hour of the overlap, targets renamed to `TARGET_COLUMNS` (`total_consumption`,
        `total_production`), `time` in `timezone`, `time_utc` in UTC.
    """
    first = max(hourly.time.min(), weather.time.min())
    last = min(hourly.time.max(), weather.time.max())
    frame = hourly[(hourly.time >= first) & (hourly.time <= last)].merge(weather, on="time", how="left")
    frame = frame.rename(columns=TARGET_COLUMNS)
    # storage stays UTC (`time_utc`); calendar features read the local `time` (Europe/Vienna in the grids)
    frame["time_utc"] = frame["time"]
    frame["time"] = frame["time"].dt.tz_convert(timezone)
    return frame.reset_index(drop=True)
