"""Fetches the INCA analysis at the weather sites: the analysis weather of the benchmark (`<data root>/inca/`, the
default output directory, `data/inca` without `--data_root`) and the reference of the weather comparisons.

The analysis is fetched at exactly the coordinates the forecast products are sampled at, so forecast and analysis
always refer to the same point. The sites are the rows of `weather_sites.csv` (`build_weather_sites.py`); the files
are `inca_<lat>_<lon>.parquet` with `time` (UTC) and one column per parameter, the layout the loaders read
(`docs/data_schema.md`). The output directory also receives `fetch_provenance.json`, `api_metadata.json` and, with
`--end latest`, `pinned_end.txt`.

The default span does not cover the paper's evaluation window and its training history; pass the span of the
paper's archive:

    PYTHONPATH=src python src/scripts/weather/fetch_inca_reference.py --start 2023-11-01 --end 2026-09-01

`--max_seconds` (default 1800) is a time budget, checked before each site that still has to be fetched: the run
then stops with exit code 2 ("time budget reached, call again to continue"). A site is written only when all its
chunks are fetched, and a site whose file already covers the span is skipped, so rerunning the same command resumes
with the next site. For the full span, pass a larger `--max_seconds` or rerun until the exit code is 0.

INCA is `inca-v1-1h-1km`, hourly, 1 km. It serves eight parameters; `--parameters` picks them (default GL, T2M,
the benchmark's `inca/` set) and `PARAMETER_COLUMNS` names their columns. The API header carries
the unit in brackets (`RR [kg m-2]`); the column drops it, the unit goes verbatim into the
directory's provenance sidecar together with a snapshot of the dataset metadata.

Plain GET requests, no header, no account, no identity of any kind.
"""
import argparse
import datetime
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.weather_study.common import GEOSPHERE_LICENCE
from rec_forecasting_benchmark.utils.cli_lists import joined_list

BASE = "https://dataset.api.hub.geosphere.at/v1/timeseries/historical/inca-v1-1h-1km"
PARAMETER_COLUMNS = {
    "GL": "grad", "T2M": "temp", "RH2M": "humidity", "TD2M": "dew_point_temp",
    "UU": "uu", "VV": "vv", "P0": "sea_level_pressure", "RR": "precipitation",
}
DEFAULT_PARAMETERS = ["GL", "T2M"]
CHUNK_DAYS = 90
SLEEP_BETWEEN_CHUNKS = 1.0
MAX_ATTEMPTS = 6
RATE_LIMIT_BACKOFF = [30, 60, 120, 240, 480]
PROVENANCE_FILE = "fetch_provenance.json"
METADATA_FILE = "api_metadata.json"
PINNED_END_FILE = "pinned_end.txt"
FILE_SIDECAR_SUFFIX = ".provenance.json"
LICENCE_ID = GEOSPHERE_LICENCE["licence_id"]
LICENCE_SOURCE = (GEOSPHERE_LICENCE["licence_source"]
                  + "; the dataset metadata returned by the API carries no licence field")
ATTRIBUTION_TEXT = ("Data: GeoSphere Austria, INCA analysis (inca-v1-1h-1km), https://data.hub.geosphere.at, "
                    "CC BY 4.0. Converted to parquet with renamed columns, values not otherwise altered.")
API_URL_PATTERN = (f"{BASE}?lat_lon=<lat>,<lon>&parameters=<code>&...&start=<YYYY-MM-DDTHH:MM>"
                   f"&end=<YYYY-MM-DDTHH:MM>&output_format=csv")


def window_url(lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp, parameters: list[str]) -> str:
    """CSV request URL of one coordinate and time window; `start` and `end` are UTC and both inclusive."""
    query = "".join(f"parameters={p}&" for p in parameters)
    return (f"{BASE}?lat_lon={lat},{lon}&{query}"
            f"start={start.strftime('%Y-%m-%dT%H:%M')}&end={end.strftime('%Y-%m-%dT%H:%M')}"
            f"&output_format=csv")


def split_header(header: str) -> tuple[str, str | None]:
    """`RR [kg m-2]` -> (`RR`, `kg m-2`); a header without brackets has no unit"""
    name, _, rest = header.partition(" [")
    return name.strip(), (rest[:-1] if rest.endswith("]") else None)


def rename_api_columns(frame: pd.DataFrame, parameters: list[str]) -> tuple[pd.DataFrame, dict[str, str | None]]:
    """API names to benchmark column names; every requested parameter must come back, units by parameter"""
    renames, units = {}, {}
    for header in frame.columns:
        name, unit = split_header(header)
        if name in PARAMETER_COLUMNS:
            renames[header] = PARAMETER_COLUMNS[name]
            units[name] = unit
    missing = [parameter for parameter in parameters if parameter not in units]
    if missing:
        raise KeyError(f"the API answer lacks the requested parameters {missing}; header {list(frame.columns)}")
    return frame.rename(columns=renames), units


def fetch_window(lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp,
                 parameters: list[str] = DEFAULT_PARAMETERS) -> tuple[pd.DataFrame, dict]:
    """Fetches one window of one coordinate; returns the frame with benchmark column names and `time` in UTC, and the
    unit of each parameter."""
    frame = pd.read_csv(window_url(lat, lon, start, end, parameters))
    frame, units = rename_api_columns(frame, parameters)
    frame["time"] = pd.to_datetime(frame["time"]).dt.tz_convert("UTC")
    return frame, units


def file_covers(target: Path, start: pd.Timestamp, end: pd.Timestamp, columns: list[str],
                needs_sidecar: bool = False) -> bool:
    """Skip only if the file covers the span and has every column; existence alone is not enough"""
    if not target.exists():
        return False
    if needs_sidecar and not target.with_name(target.name + FILE_SIDECAR_SUFFIX).exists():
        return False
    if not set(columns) <= set(pq.read_schema(target).names):
        return False
    covered = pd.read_parquet(target, columns=["time"])["time"]
    return covered.min() <= start and covered.max() >= end - pd.Timedelta(hours=1)


def site_postcondition(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """What is wrong with one site's series: row count, duplicate or missing hours, time zone"""
    problems = []
    expected = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    if str(frame["time"].dt.tz) != "UTC":
        problems.append(f"time zone {frame['time'].dt.tz}")
    if frame["time"].duplicated().any():
        problems.append(f"{int(frame['time'].duplicated().sum())} duplicate hours")
    if len(frame) != len(expected):
        problems.append(f"{len(frame)} rows, expected {len(expected)}")
    missing = expected.difference(pd.DatetimeIndex(frame["time"]))
    if len(missing):
        problems.append(f"{len(missing)} hours absent, first {missing[0]}")
    return problems


def resolve_end(end: str, output_dir: Path, metadata: dict) -> pd.Timestamp:
    """`latest` = the hour after the dataset's last hour, pinned in the output directory on first use so that a
    requeued or resumed job fetches the same span as the first invocation"""
    if end != "latest":
        return pd.Timestamp(end, tz="UTC")
    pinned = output_dir / PINNED_END_FILE
    if pinned.exists():
        return pd.Timestamp(pinned.read_text().strip())
    resolved = pd.Timestamp(metadata["end_time"]).tz_convert("UTC").floor("h") + pd.Timedelta(hours=1)
    pinned.write_text(f"{resolved.isoformat()}\n")
    return resolved


def write_atomically(frame: pd.DataFrame, target: Path) -> None:
    """Writes `frame` to a temporary sibling file and renames it onto `target`."""
    temporary = target.with_name(target.name + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(target)


def file_sidecar(target: Path, frame: pd.DataFrame, **fields) -> dict:
    """Writes the `<file>.provenance.json` of one site file (source, licence, sha256, rows, span, `fields`)."""
    return write_sidecar(target.with_name(target.name + FILE_SIDECAR_SUFFIX), device=None, model_class=None, seed=None,
                         dataset=BASE, api_url_pattern=API_URL_PATTERN, licence_id=LICENCE_ID,
                         licence_source=LICENCE_SOURCE, attribution_text=ATTRIBUTION_TEXT,
                         file=target.name, file_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                         rows=len(frame), first_hour_utc=str(frame["time"].min()),
                         last_hour_utc=str(frame["time"].max()), **fields)


def fetch_metadata() -> dict:
    """The dataset metadata of the INCA API (parameters, units, available span)."""
    with urllib.request.urlopen(f"{BASE}/metadata", timeout=60) as response:
        return json.load(response)


def main() -> int:
    """Fetches the sites and returns the exit code: 0 complete, 1 postcondition failed, 2 time budget used up."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weather_sites_csv", default=None,
                        help="site table of build_weather_sites.py (site, lat, lon)"
                             " (default: <data_root>/weather_downloads/weather_sites.csv,"
                             " or data/weather_downloads/weather_sites.csv without --data_root)")
    parser.add_argument("--output_dir", default=None,
                        help="directory of the inca_<lat>_<lon>.parquet files"
                             " (default: <data_root>/inca, or data/inca without --data_root)")
    parser.add_argument("--start", default="2024-12-01", help="first hour fetched, UTC, inclusive")
    parser.add_argument("--end", default="2026-06-01", help="exclusive; `latest` = hour after the dataset's last hour, "
                        "pinned in the output directory")
    parser.add_argument("--chunk_days", type=int, default=CHUNK_DAYS,
                        help="days per request; one request of five years and eight parameters was accepted, "
                             "the hourly quota is 240 requests")
    parser.add_argument("--per_file_provenance", action="store_true",
                        help="a sibling <file>.provenance.json per parquet; a file without one is refetched")
    parser.add_argument("--parameters", nargs="+", default=",".join(DEFAULT_PARAMETERS),
                        help=f"space or comma separated INCA parameters out of {', '.join(PARAMETER_COLUMNS)}")
    parser.add_argument("--only_sites", nargs="+", default=None,
                        help="site names <lat>_<lon> (four decimals; the site column of weather_sites.csv with _ for "
                             "the comma), "
                             "for smoke runs")
    parser.add_argument("--max_seconds", type=int, default=1800,
                        help="time budget in seconds, checked before each site still to fetch; when it is used "
                             "up the run stops with exit code 2. Complete sites are kept and skipped on the next "
                             "call, so rerun the command to continue, or pass a larger value for the full span")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; only sets the default paths of this entry point")
    args = parser.parse_args()
    args.weather_sites_csv = args.weather_sites_csv or str(
        Path(args.data_root or "data") / "weather_downloads/weather_sites.csv")
    args.output_dir = args.output_dir or str(Path(args.data_root or "data") / "inca")
    args.parameters = joined_list(args.parameters)
    args.only_sites = joined_list(args.only_sites)
    parameters = [p.strip() for p in args.parameters.split(",") if p.strip()]
    unknown = [p for p in parameters if p not in PARAMETER_COLUMNS]
    if unknown:
        raise SystemExit(f"unknown INCA parameters {unknown}; known: {list(PARAMETER_COLUMNS)}")
    columns = [PARAMETER_COLUMNS[p] for p in parameters]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(args.weather_sites_csv)
    if args.only_sites:
        site_names = sites["site"].str.replace(",", "_")
        unknown = sorted(set(args.only_sites.split(",")) - set(site_names))
        if unknown:
            raise SystemExit(f"--only_sites names no site of {args.weather_sites_csv}: {unknown}")
        sites = sites[site_names.isin(args.only_sites.split(","))]
    start = pd.Timestamp(args.start, tz="UTC")
    stop_at = time.time() + args.max_seconds
    requested_at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    metadata = fetch_metadata()
    (output_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
    end = resolve_end(args.end, output_dir, metadata)
    sites_csv_sha256 = hashlib.sha256(Path(args.weather_sites_csv).read_bytes()).hexdigest()
    units: dict[str, str | None] = {}
    problems: dict[str, list[str]] = {}
    complete = True

    for site in sites.itertuples():
        target = output_dir/f"inca_{site.site.replace(',', '_')}.parquet"
        if file_covers(target, start, end, columns, args.per_file_provenance):
            continue
        if target.exists():
            print(f"{site.site}: refetching, on disk the span or a column is missing", flush=True)
        if time.time() > stop_at:
            print("time budget reached, call again to continue")
            complete = False
            break
        chunks = []
        cursor = start
        while cursor < end:
            chunk_end = min(cursor + pd.Timedelta(days=args.chunk_days), end)
            for attempt in range(MAX_ATTEMPTS):
                try:
                    chunk, chunk_units = fetch_window(site.lat, site.lon, cursor,
                                                      chunk_end - pd.Timedelta(hours=1), parameters)
                    chunks.append(chunk)
                    break
                except KeyError:
                    raise
                except Exception as error:  # noqa: BLE001 - the API rate limits under load
                    if attempt == MAX_ATTEMPTS - 1:
                        raise
                    # a 429 means the whole client is throttled, not that this one request was
                    # unlucky: back off far longer than for a transient error.
                    throttled = "429" in str(error)
                    pause = RATE_LIMIT_BACKOFF[min(attempt, len(RATE_LIMIT_BACKOFF) - 1)] if throttled \
                        else 5 * (attempt + 1)
                    print(f"  retry {site.site} {cursor.date()}: {type(error).__name__}"
                          f"{' (rate limited)' if throttled else ''}, sleeping {pause}s", flush=True)
                    time.sleep(pause)
            for name, unit in chunk_units.items():
                if units.setdefault(name, unit) != unit:
                    raise ValueError(f"unit of {name} changed from {units[name]} to {unit} at {site.site}")
            cursor = chunk_end
            time.sleep(SLEEP_BETWEEN_CHUNKS)
        frame = pd.concat(chunks, ignore_index=True).drop_duplicates("time").sort_values("time")
        frame = frame[["time", *columns, *[c for c in ("lat", "lon") if c in frame.columns]]]
        write_atomically(frame, target)
        if args.per_file_provenance:
            file_sidecar(target, frame, site=site.site, requested_lat=float(site.lat), requested_lon=float(site.lon),
                         parameters=parameters, columns=dict(zip(parameters, columns)), api_units=dict(units),
                         start=str(start), end_exclusive=str(end), chunk_days=args.chunk_days,
                         retrieved_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                         argv=sys.argv, sites_csv=str(args.weather_sites_csv),
                         sites_csv_sha256=sites_csv_sha256)
        site_problems = site_postcondition(frame, start, end)
        if site_problems:
            problems[site.site] = site_problems
        nulls = {column: int(frame[column].isna().sum()) for column in columns}
        print(f"{site.site}: {len(frame)} hours {frame['time'].min()} to {frame['time'].max()}, nulls {nulls}, "
              f"grid point {frame['lat'].iloc[0] if 'lat' in frame else '-'},"
              f"{frame['lon'].iloc[0] if 'lon' in frame else '-'}", flush=True)

    on_disk = []
    for path in sorted(output_dir.glob("inca_*.parquet")):
        times = pd.read_parquet(path, columns=["time"])["time"]
        on_disk.append(dict(file=path.name, rows=len(times), first=str(times.min()), last=str(times.max())))
    write_sidecar(output_dir / PROVENANCE_FILE, device=None, model_class=None, seed=None,
                  config=dict(argv=sys.argv, parameters=parameters, columns=dict(zip(parameters, columns)),
                              start=str(start), end_exclusive=str(end), dataset=BASE),
                  api_units=units, requested_at_utc=requested_at,
                  sites_csv=str(args.weather_sites_csv),
                  sites_csv_sha256=sites_csv_sha256,
                  metadata_file=METADATA_FILE, files=on_disk, postcondition_problems=problems)
    if problems:
        print(f"postcondition failed: {problems}")
        return 1
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
