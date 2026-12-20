"""Fetches GeoSphere TAWES station series (global radiation, 2 m temperature) at the stations nearest to the sites,
the input of `determine_inca_gl_convention.py`.

Stations: those of the dataset `klima-v2-10min` with a pyranometer, valid over the whole window. The `--k` nearest
per site are fetched (10-min `cglo`, `tl` and their quality flags), the 10-min stamp convention is measured against
the clear-sky curve, the series are aggregated to hourly interval-end values (`rec_forecasting_benchmark/weather_study/tawes.py`), and
per site the nearest station whose hourly GHI coverage reaches `--minimum_coverage` is mapped
(`station_site_map.csv`). The sites are the distinct coordinates of the sites table (`sites.csv` of the data root,
or `--sites_csv`), named `<lat>_<lon>` with four decimals.

Outputs under `--output_dir`, each with a `.provenance.json` sidecar: `10min/tawes_<station>_10min.parquet`,
`tawes_<station>.parquet`, `station_candidates.csv`, `station_site_map.csv`, `stamp_convention.csv`. A station whose
10-min file and sidecar exist is not fetched again; `--end latest` is pinned on first use.

    PYTHONPATH=src python src/scripts/weather/fetch_tawes_reference.py --data_root data \\
        --start 2024-12-01 --end 2026-10-01

Plain anonymous GET requests, no account, no header, no identity of any kind.
"""
import argparse
import datetime
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.benchmark.run import data_loading
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.weather_study import tawes
from rec_forecasting_benchmark.weather_study.common import (GEOSPHERE_LICENCE, has_valid_sidecar, load_sites,
                                                            sidecar_path, write_file_sidecar, write_parquet_atomically)
from rec_forecasting_benchmark.utils.cli_lists import joined_list

ATTRIBUTION = ("Data: GeoSphere Austria, station data (10 min), dataset klima-v2-10min (TAWES network), "
               "https://data.hub.geosphere.at, CC BY 4.0; {modification}.")
MAX_ATTEMPTS = 6
RATE_LIMIT_BACKOFF = [30, 60, 120, 240, 480]
PINNED_END_FILE = "pinned_end.txt"


def http_text(url: str) -> str:
    """GET `url` as text; retries HTTP 429 and 5xx and connection errors with backoff, other HTTP errors raise."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                return response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == MAX_ATTEMPTS - 1:
                raise
            pause = RATE_LIMIT_BACKOFF[min(attempt, len(RATE_LIMIT_BACKOFF) - 1)] if error.code == 429 \
                else 10 * (attempt + 1)
        except urllib.error.URLError:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            pause = 10 * (attempt + 1)
        print(f"  retry in {pause}s: {url[:120]}", flush=True)
        time.sleep(pause)
    raise RuntimeError("unreachable")


def resolve_end(end: str, output_dir: Path, metadata: dict) -> pd.Timestamp:
    """`end` as a UTC timestamp; `latest` = the dataset's last hour, pinned in the output directory on first use."""
    if end != "latest":
        return pd.Timestamp(end, tz="UTC")
    pinned = output_dir / PINNED_END_FILE
    if pinned.exists():
        return pd.Timestamp(pinned.read_text().strip())
    resolved = pd.Timestamp(metadata["end_time"]).tz_localize("UTC").floor("h") \
        if pd.Timestamp(metadata["end_time"]).tzinfo is None else pd.Timestamp(metadata["end_time"]).floor("h")
    pinned.write_text(f"{resolved.isoformat()}\n")
    return resolved


def fetch_station(station_id: str, start: pd.Timestamp, end: pd.Timestamp, chunk_days: int) -> pd.DataFrame:
    """10-min series of one station between `start` and `end` (UTC, both inclusive), fetched in `chunk_days` chunks."""
    chunks, cursor = [], start
    while cursor < end:
        chunk_end = min(cursor + pd.Timedelta(days=chunk_days), end)
        chunks.append(tawes.parse_response(http_text(tawes.request_url(station_id, cursor, chunk_end))))
        cursor = chunk_end
        time.sleep(1.0)
    frame = pd.concat(chunks, ignore_index=True).drop_duplicates("time").sort_values("time")
    return frame[(frame["time"] >= start) & (frame["time"] <= end)].reset_index(drop=True)


def main(argv=None) -> int:
    """Fetches the stations near the sites and writes the station files, candidates and site map."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md (its sites.csv)")
    parser.add_argument("--sites_csv", default=None, help="sites table; default <data_root>/sites.csv")
    parser.add_argument("--output_dir", default=None, help="directory of the station files"
                                                           " (default: <data_root>/weather_downloads/tawes,"
                                                           " or data/weather_downloads/tawes without --data_root)")
    parser.add_argument("--start", default="2024-12-01", help="first 10-min stamp, UTC, inclusive")
    parser.add_argument("--end", default="latest", help="inclusive last 10-min stamp; `latest` pins the dataset end")
    parser.add_argument("--k", type=int, default=3, help="nearest radiation stations fetched per site")
    parser.add_argument("--minimum_coverage", type=float, default=0.9,
                        help="share of hours with a complete GHI hour a mapped station must reach")
    parser.add_argument("--chunk_days", type=int, default=366, help="days per request")
    parser.add_argument("--only_sites", nargs="+", default=None,
                        help="site names <lat>_<lon> (four decimals; the site column of weather_sites.csv with _ for "
                             "the comma), "
                             "for smoke runs")
    args = parser.parse_args(argv)
    args.only_sites = joined_list(args.only_sites)
    if args.data_root:
        data_loading.set_data_root(args.data_root)
    args.output_dir = args.output_dir or str(Path(args.data_root or "data") / "weather_downloads/tawes")

    output_dir = Path(args.output_dir)
    (output_dir / "10min").mkdir(parents=True, exist_ok=True)
    sites_file = Path(args.sites_csv) if args.sites_csv else data_loading.sites_csv_path()
    sites = load_sites(sites_file)
    if args.only_sites:
        unknown = sorted(set(args.only_sites.split(",")) - set(sites["site"]))
        if unknown:
            raise SystemExit(f"--only_sites names no site of {sites_file}: {unknown}")
        sites = sites[sites["site"].isin(args.only_sites.split(","))]
    metadata = json.loads(http_text(f"{tawes.BASE}/metadata"))
    (output_dir / "api_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    start = pd.Timestamp(args.start, tz="UTC")
    end = resolve_end(args.end, output_dir, metadata)
    units = {p["name"]: p.get("unit") for p in metadata["parameters"] if p["name"] in tawes.PARAMETERS}
    stations = tawes.radiation_stations(metadata, start, end)
    candidates = tawes.nearest_candidates(sites, stations, args.k)
    print(f"{len(sites)} sites, {len(stations)} radiation stations valid over {start} .. {end}, "
          f"{candidates['station_id'].nunique()} candidates", flush=True)
    source = dict(dataset=tawes.DATASET, base_url=tawes.BASE,
                  url_pattern=tawes.request_url("<station>", start, end).replace(start.strftime('%Y-%m-%dT%H:%M'),
                                                                                  "<start>"),
                  parameters=tawes.PARAMETERS, api_units=units)

    raw_frames = {}
    for station_id in sorted(candidates["station_id"].unique(), key=int):
        target = output_dir / "10min" / f"tawes_{station_id}_10min.parquet"
        if has_valid_sidecar(target):
            raw_frames[station_id] = pd.read_parquet(target)
            continue
        frame = fetch_station(station_id, start, end, args.chunk_days)
        write_parquet_atomically(frame, target)
        write_file_sidecar(target, licence=GEOSPHERE_LICENCE,
                           attribution_text=ATTRIBUTION.format(modification="10-min values as served, converted to "
                                                                             "parquet"),
                           source=source, sites_file=sites_file, station_id=station_id, rows=len(frame),
                           first_stamp_utc=str(frame["time"].min()), last_stamp_utc=str(frame["time"].max()),
                           start=str(start), end_inclusive=str(end), argv=sys.argv)
        raw_frames[station_id] = frame
        print(f"station {station_id}: {len(frame)} rows {frame['time'].min()} .. {frame['time'].max()}, "
              f"cglo null {int(frame['cglo'].isna().sum())}, tl null {int(frame['tl'].isna().sum())}", flush=True)

    station_rows = candidates.drop_duplicates("station_id").set_index("station_id")
    conventions = []
    for station_id, frame in raw_frames.items():
        measured = tawes.stamp_offset_minutes(frame, station_rows.loc[station_id, "station_lat"],
                                              station_rows.loc[station_id, "station_lon"])
        conventions.append(dict(station_id=station_id, **measured))
    conventions = pd.DataFrame(conventions)
    pooled_shift = float(conventions["median_shift_minutes"].median())
    convention = tawes.convention_from_shift(pooled_shift)
    print(f"stamp convention: pooled median shift {pooled_shift:+.2f} min over {len(conventions)} stations "
          f"-> {convention}", flush=True)
    conventions["pooled_median_shift_minutes"] = pooled_shift
    conventions["convention"] = convention

    coverage = []
    for station_id, frame in raw_frames.items():
        hourly = tawes.hourly_series(frame, convention, start, end)
        target = output_dir / f"tawes_{station_id}.parquet"
        hourly.insert(1, "station_id", station_id)
        write_parquet_atomically(hourly, target)
        write_file_sidecar(target, licence=GEOSPHERE_LICENCE,
                           attribution_text=ATTRIBUTION.format(modification="aggregated from 10-min to hourly "
                                                                             "interval-end values"),
                           source=dict(source, derived_from=f"10min/tawes_{station_id}_10min.parquet"),
                           sites_file=sites_file, station_id=station_id, rows=len(hourly),
                           aggregation=dict(stamp_convention=convention, pooled_median_shift_minutes=pooled_shift,
                                            time_utc="interval end H of (H-1h, H]",
                                            ghi="mean of the six 10-min cglo values of (H-1h, H], NaN unless all six "
                                                "present; ghi_n counts present values, ghi_n_checked those with flag "
                                                "in 10-12/20-22",
                                            t2m="10-min tl at stamp H (instantaneous), t2m_flag its quality code",
                                            t2m_hour_mean="mean of the six tl values of the hour, NaN unless six"),
                           first_hour_utc=str(hourly["time_utc"].min()), last_hour_utc=str(hourly["time_utc"].max()),
                           argv=sys.argv)
        coverage.append(dict(station_id=station_id, hours=len(hourly),
                             ghi_coverage=round(float(hourly["ghi"].notna().mean()), 4),
                             ghi_checked_share=round(float((hourly["ghi_n_checked"] == 6).mean()), 4),
                             t2m_coverage=round(float(hourly["t2m"].notna().mean()), 4)))
    coverage = pd.DataFrame(coverage)
    chosen = tawes.choose_stations(candidates, coverage, args.minimum_coverage)
    station_map = chosen[["station_id", "site", "distance_km", "rank", "station_name", "station_lat", "station_lon",
                          "station_altitude_m", "ghi_coverage", "ghi_checked_share", "t2m_coverage", "below_minimum"]]

    tables = {"station_candidates.csv": candidates.merge(coverage, on="station_id", how="left"),
              "station_site_map.csv": station_map, "stamp_convention.csv": conventions}
    for name, table in tables.items():
        target = output_dir / name
        temporary = target.with_name(name + ".tmp")
        table.to_csv(temporary, index=False)
        temporary.replace(target)
        write_file_sidecar(target, licence=GEOSPHERE_LICENCE,
                           attribution_text=ATTRIBUTION.format(modification="derived table"), source=source,
                           sites_file=sites_file, rows=len(table), minimum_coverage=args.minimum_coverage, k=args.k,
                           argv=sys.argv)
    write_sidecar(output_dir / "fetch_provenance.json",
                  finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                  argv=sys.argv, start=str(start), end_inclusive=str(end), stations=len(raw_frames),
                  sites=len(sites), stamp_convention=convention, pooled_median_shift_minutes=pooled_shift)
    print(station_map.to_string(index=False))
    missing_sidecars = [p.name for p in output_dir.rglob("*.parquet") if not sidecar_path(p).exists()]
    if missing_sidecars:
        print(f"files without sidecar: {missing_sidecars}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
