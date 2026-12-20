"""AIFS 12 UTC (benchmark) against 18 UTC of D-1, both against INCA, lead hours 24-71.

    PYTHONPATH=src python src/scripts/weather/compare_aifs_cycles.py \
        --output_dir <output_dir>

Reads the benchmark's 12 UTC archive (`data/weather_downloads/raw/aifs/<D-1>.parquet`, nearest grid point), the
weather study's 18 UTC archive (`data/weather_downloads/raw/aifs_single/<D-1>_18.parquet`, nearest grid point,
with the publication time of every object) and the INCA analysis per site. Writes `paired_errors.parquet`,
`summary_by_channel.csv`, `summary_by_site.csv`, `summary_by_season.csv`, `availability_18z.csv`,
`missing_runs.csv` (origin days without both runs) and `provenance.json`. Local files only. The input paths are
defaults under `<data_root>/` (`data/` without `--data_root`); pass them explicitly for another layout.
"""

import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.weather_study import nwp_cycle_comparison as cycles
from rec_forecasting_benchmark.benchmark.run.cell_runner import select_forecast_issue
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
           9: "SON", 10: "SON", 11: "SON"}
LAST_STEP_NEEDED_18Z = 54


def main() -> None:
    """Pairs the 12 UTC and 18 UTC errors per origin day and writes the comparison tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", required=True, help="directory of the comparison tables")
    parser.add_argument("--first_origin", default="2025-06-04", help="first origin day compared (the run day D-1 of "
                                                                     "issue day D), inclusive")
    parser.add_argument("--last_origin", default="2026-08-28", help="last origin day compared (the run day D-1 of "
                                                                    "issue day D), inclusive")
    parser.add_argument("--raw_dir_12z", default=None,
                        help="product folder of the 12 UTC AIFS archive (download_nwp_provider_archives.py)"
                             " (default: <data_root>/weather_downloads/raw/aifs,"
                             " or data/weather_downloads/raw/aifs without --data_root)")
    parser.add_argument("--raw_dir_18z", default=None,
                        help="product folder of the 18 UTC AIFS Single archive (download_weather_study_nwp.py)"
                             " (default: <data_root>/weather_downloads/raw/aifs_single,"
                             " or data/weather_downloads/raw/aifs_single without --data_root)")
    parser.add_argument("--inca_dir", default=None,
                        help="INCA analysis files inca_<lat>_<lon>.parquet"
                             " (default: <data_root>/inca, or data/inca without --data_root)")
    parser.add_argument("--weather_sites_csv", default=None,
                        help="site table of build_weather_sites.py (site, lat, lon)"
                             " (default: <data_root>/weather_downloads/weather_sites.csv,"
                             " or data/weather_downloads/weather_sites.csv without --data_root)")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; only sets the default paths of this entry point")
    arguments = parser.parse_args()
    arguments.raw_dir_12z = arguments.raw_dir_12z or str(
        pathlib.Path(arguments.data_root or "data") / "weather_downloads/raw/aifs")
    arguments.raw_dir_18z = arguments.raw_dir_18z or str(
        pathlib.Path(arguments.data_root or "data") / "weather_downloads/raw/aifs_single")
    arguments.inca_dir = arguments.inca_dir or str(pathlib.Path(arguments.data_root or "data") / "inca")
    arguments.weather_sites_csv = arguments.weather_sites_csv or str(
        pathlib.Path(arguments.data_root or "data") / "weather_downloads/weather_sites.csv")

    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(arguments.weather_sites_csv)["site"].tolist()
    truth_hourly = {site: pd.read_parquet(pathlib.Path(arguments.inca_dir) / f"inca_{site.replace(',', '_')}.parquet",
                                          columns=["time", "temp", "grad"]) for site in sites}
    paired_frames, availability, missing = [], [], []
    for origin_date in pd.date_range(arguments.first_origin, arguments.last_origin, freq="D"):
        stem = origin_date.strftime("%Y%m%d")
        path_12, path_18 = pathlib.Path(arguments.raw_dir_12z) / f"{stem}.parquet", \
            pathlib.Path(arguments.raw_dir_18z) / f"{stem}_18.parquet"
        if not (path_12.exists() and path_18.exists()):
            missing.append(dict(origin=origin_date.date(), has_12z=path_12.exists(), has_18z=path_18.exists()))
            continue
        run_12 = pd.read_parquet(path_12)
        raw_18 = pd.read_parquet(path_18)
        run_18 = cycles.weather_study_run_to_long(raw_18)
        run_12, run_18 = run_12[run_12["site"].isin(sites)], run_18[run_18["site"].isin(sites)]
        valid_times = cycles.lead_window_valid_times(origin_date)
        truth = {site: cycles.inca_window_truth(truth_hourly[site], valid_times) for site in sites}
        paired_frames.append(cycles.paired_errors(run_12, run_18, truth, valid_times).assign(origin=origin_date))
        issue = select_forecast_issue(origin_date.tz_localize("Europe/Vienna"), "Europe/Vienna", 3)
        needed = raw_18[(raw_18["sampling"] == "nearest") & (raw_18["lead_h"] <= LAST_STEP_NEEDED_18Z)]
        last_published = pd.to_datetime(needed["published_utc"], utc=True).max()
        availability.append(dict(origin=origin_date.date(), issue_utc=issue, last_published_18z=last_published,
                                 public_at_issue=bool(last_published < issue),
                                 margin_hours=(issue - last_published).total_seconds() / 3600))
    paired = pd.concat(paired_frames, ignore_index=True)
    paired["season"] = paired["valid_time"].dt.month.map(SEASONS)
    paired.to_parquet(out_dir / "paired_errors.parquet", index=False)
    by_channel = cycles.summarise(paired, ["channel"])
    by_channel.to_csv(out_dir / "summary_by_channel.csv", index=False)
    cycles.summarise(paired, ["channel", "site"]).to_csv(out_dir / "summary_by_site.csv", index=False)
    cycles.summarise(paired, ["channel", "season"]).to_csv(out_dir / "summary_by_season.csv", index=False)
    availability = pd.DataFrame(availability)
    availability.to_csv(out_dir / "availability_18z.csv", index=False)
    pd.DataFrame(missing).to_csv(out_dir / "missing_runs.csv", index=False)
    print(by_channel.to_string(index=False))
    print(f"origins compared: {paired.origin.nunique()}, missing runs: {len(missing)}; 18z public at issue on "
          f"{int(availability.public_at_issue.sum())} of {len(availability)} origins, "
          f"min margin {availability.margin_hours.min():.2f} h")
    write_sidecar(out_dir / "provenance.json", argv=sys.argv[1:], first_origin=arguments.first_origin,
                  last_origin=arguments.last_origin, archive_12z=arguments.raw_dir_12z,
                  archive_18z=arguments.raw_dir_18z,
                  inca_dir=arguments.inca_dir, sampling="nearest", last_step_needed_18z=LAST_STEP_NEEDED_18Z,
                  n_origins=int(paired.origin.nunique()), n_missing=len(missing))


if __name__ == "__main__":
    main()
