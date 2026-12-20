"""Measures the time convention of INCA global radiation (GL) at the sites: is the value stamped t the state at t or a
mean over an hour (INCA radiation convention)? No network access; reads the INCA files
and the TAWES station files.

Per site: centroid shift of INCA GL against the clear-sky curve on clear days (`references.hourly_centroid_shift`),
and the same for the mapped TAWES hourly series as a control (an interval-end mean by construction, so it must give
about +30 min). At sites within `--max_distance_km` of their station: correlation and RMSE of INCA GL(t) against the
station's instant at t and its means over (t-1h, t], (t-30min, t+30min] and (t, t+1h], on daylight hours (solar
zenith < 90° at t).

Inputs: the sites table (`sites.csv` of the data root, or `--sites_csv`), `--inca_dir` with `inca_<lat>_<lon>.parquet`
(`fetch_inca_reference.py`) and `--tawes_dir` with `station_site_map.csv`, `tawes_<station>.parquet` and
`10min/tawes_<station>_10min.parquet` (`fetch_tawes_reference.py` on the same sites table).
Outputs in `--output_dir`: `inca_gl_convention_sites.csv` and `inca_gl_convention.json`, each with a
`.provenance.json` sidecar.

    PYTHONPATH=src python src/scripts/weather/determine_inca_gl_convention.py --data_root data \\
        --start 2024-12-01 --end 2026-10-01
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.benchmark.run import data_loading
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.weather_study import references
from rec_forecasting_benchmark.weather_study.common import GEOSPHERE_LICENCE, load_sites, sha256_of, sidecar_path

ATTRIBUTION = ("Derived from GeoSphere Austria data: INCA analysis (inca-v1-1h-1km) and station data "
               "(klima-v2-10min), https://data.hub.geosphere.at, CC BY 4.0.")
SITES_OUTPUT = "inca_gl_convention_sites.csv"
SUMMARY_OUTPUT = "inca_gl_convention.json"


def site_row(site, inca_dir: Path, tawes_dir: Path, station_map: pd.DataFrame, start: pd.Timestamp,
             end: pd.Timestamp, max_distance_km: float) -> dict:
    """One output row of a site: the clear-sky centroid shift of INCA GL and of the mapped station, plus, within
    `max_distance_km`, the correlation and RMSE of INCA GL against each station window on daylight hours.

    Args:
        start: first hour read, UTC, inclusive.
        end: last hour read, UTC, exclusive.

    Raises:
        KeyError: the site has no row in `station_site_map.csv`.
    """
    inca = pd.read_parquet(inca_dir / f"inca_{site.site}.parquet", columns=["time", "grad"])
    inca["time"] = pd.to_datetime(inca["time"], utc=True)
    inca = inca[(inca["time"] >= start) & (inca["time"] < end)].set_index("time")["grad"]
    mapped = station_map[station_map["site"] == site.site]
    if mapped.empty:
        raise KeyError(f"site {site.site} has no row in {tawes_dir / 'station_site_map.csv'}")
    mapped = mapped.iloc[0]
    tawes = pd.read_parquet(tawes_dir / f"tawes_{mapped.station_id}.parquet")
    tawes["time_utc"] = pd.to_datetime(tawes["time_utc"], utc=True)
    tawes = tawes[(tawes["time_utc"] >= start) & (tawes["time_utc"] < end)].set_index("time_utc")["ghi"]
    row = dict(site=site.site, station_id=mapped.station_id, distance_km=float(mapped.distance_km),
               **{f"inca_{k}": v for k, v in references.hourly_centroid_shift(inca, site.lat, site.lon).items()},
               **{f"tawes_{k}": v for k, v in references.hourly_centroid_shift(
                   tawes, mapped.station_lat, mapped.station_lon).items()})
    if mapped.distance_km <= max_distance_km:
        ten_minute = pd.read_parquet(tawes_dir / "10min" / f"tawes_{mapped.station_id}_10min.parquet",
                                     columns=["time", "cglo"])
        ten_minute["time"] = pd.to_datetime(ten_minute["time"], utc=True)
        windows = references.station_windows(ten_minute, inca.index)
        zenith = pvlib.solarposition.get_solarposition(inca.index, site.lat, site.lon)["zenith"]
        row.update(references.window_correlations(inca, windows, zenith < 90))
    return row


def summarise(table: pd.DataFrame, max_distance_km: float, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """The verdict of `inca_gl_convention.json`: median INCA and station centroid shifts, the convention they imply,
    and, over the near sites, the RMSE votes and the mean correlation and RMSE per station window."""
    near = table[table["distance_km"] <= max_distance_km]
    rmse_columns = [f"rmse_{name}" for name in references.WINDOWS]
    best_window_votes = near[rmse_columns].idxmin(axis=1).str.removeprefix("rmse_").value_counts().to_dict() \
        if len(near) else {}
    inca_shift = float(table["inca_median_shift_minutes"].median())
    return dict(sites=len(table), near_sites=len(near), max_distance_km=max_distance_km,
                window=[str(start), str(end)],
                inca_centroid_shift_minutes_median=inca_shift,
                inca_centroid_convention=references.convention_from_centroid(inca_shift)
                if np.isfinite(inca_shift) else None,
                tawes_control_shift_minutes_median=float(table["tawes_median_shift_minutes"].median()),
                best_window_votes_by_rmse=best_window_votes,
                mean_corr_by_window={name: float(near[f"corr_{name}"].mean()) for name in references.WINDOWS}
                if len(near) else {},
                mean_rmse_by_window={name: float(near[f"rmse_{name}"].mean()) for name in references.WINDOWS}
                if len(near) else {})


def main(argv=None) -> int:
    """Runs the check over all sites; exit code 1 when the INCA centroid shift is not finite."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md (default of --sites_csv and --inca_dir)")
    parser.add_argument("--sites_csv", default=None,
                        help="sites table; default <data_root>/sites.csv (the table fetch_tawes_reference.py used)")
    parser.add_argument("--inca_dir", default=None,
                        help="INCA analysis files inca_<lat>_<lon>.parquet; default <data root>/inca")
    parser.add_argument("--tawes_dir", default=None,
                        help="output directory of fetch_tawes_reference.py"
                             " (default: <data_root>/weather_downloads/tawes,"
                             " or data/weather_downloads/tawes without --data_root)")
    parser.add_argument("--output_dir", default="outputs/inca_radiation_convention",
                        help="directory of the two output tables")
    parser.add_argument("--start", default="2024-12-01", help="first hour read, UTC, inclusive")
    parser.add_argument("--end", default="2026-10-01", help="last hour read, UTC, exclusive")
    parser.add_argument("--max_distance_km", type=float, default=5.0,
                        help="sites within this distance of their station get the window correlations")
    args = parser.parse_args(argv)
    if args.data_root:
        data_loading.set_data_root(args.data_root)
    args.tawes_dir = args.tawes_dir or str(Path(args.data_root or "data") / "weather_downloads/tawes")

    sites_file = Path(args.sites_csv) if args.sites_csv else data_loading.sites_csv_path()
    sites = load_sites(sites_file)
    inca_dir = data_loading.under_data_root(args.inca_dir or data_loading.ANALYSIS_WEATHER_DIRECTORY)
    tawes_dir = Path(args.tawes_dir)
    station_map = pd.read_csv(tawes_dir / "station_site_map.csv", dtype={"station_id": str})
    start, end = pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")

    rows = []
    for site in sites.itertuples():
        row = site_row(site, inca_dir, tawes_dir, station_map, start, end, args.max_distance_km)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    table = pd.DataFrame(rows)
    summary = summarise(table, args.max_distance_km, start, end)
    print(json.dumps(summary, indent=2), flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / SITES_OUTPUT, index=False)
    (output_dir / SUMMARY_OUTPUT).write_text(json.dumps(summary, indent=2) + "\n")
    for path in (output_dir / SITES_OUTPUT, output_dir / SUMMARY_OUTPUT):
        write_sidecar(sidecar_path(path), file=path.name, file_sha256=sha256_of(path), argv=sys.argv,
                      licence_id=GEOSPHERE_LICENCE["licence_id"], licence_source=GEOSPHERE_LICENCE["licence_source"],
                      attribution_text=ATTRIBUTION, sites_file=str(sites_file), sites_sha256=sha256_of(sites_file),
                      inputs=[str(inca_dir), str(tawes_dir)])
    return 0 if summary["inca_centroid_convention"] is not None else 1


if __name__ == "__main__":
    sys.exit(main())
