"""Builds the AIFS forecast weather tier for every site of the benchmark.

Reads the daily point archive written by `download_nwp_provider_archives.py --product aifs --cycle 12 --max_lead 60
--start 2024-12-01 --end 2026-09-01` (the tier needs steps 6-60 of the 12z run), de-accumulates the radiation, puts
every run on the hourly INCA-like grid keyed by its issue time (03:00 local on the day after the run) and writes one
parquet plus one coverage csv per site into `--output_dir`. The archive may still be growing: whatever days exist are
processed and the coverage table names the missing ones.

`--start` and `--end` are issue days, half open. The run that serves an issue day is the 12z run of the day before
(`--run_cycle_hour_utc 12`, the default). For the 18z run use `--run_cycle_hour_utc 18 --archive_format
weather_study --tier_name aifs18 --raw_dir data/weather_downloads/raw/aifs_single` (the folder
`download_weather_study_nwp.py --product aifs_single` writes); this format drops the issue days whose required steps
were published after the issue time.

Two causal post-processing steps of the temperature run by default: a climatological diurnal shape for the
interpolation between the six-hourly samples and a per-site bias correction on a trailing window
(`rec_forecasting_benchmark/benchmark/run/forecast_postprocessing.py`). `--raw_output` turns both off and writes the uncorrected tier of the paper's forecast-weather experiments; write
it with `--output_dir data/aifs_tier_raw`, the directory `grid_raw_aifs.yaml` and
`compare_forecast_weather_products.py --tier_raw_dir` read, since the file names equal those of the main tier.

The diurnal shape and the bias correction read the analysis weather `inca/` of the data root (`--data_root`, else
`BENCHMARK_DATA_ROOT`).
"""
import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from rec_forecasting_benchmark.benchmark.run.data_loading import load_analysis_weather_for_site, set_data_root
from rec_forecasting_benchmark.benchmark.run.forecast_postprocessing import (
    apply_bias_correction,
    fit_diurnal_shape,
    rolling_bias_by_issue,
)
from rec_forecasting_benchmark.nwp_forecast_tier import (
    ARCHIVE_FORMATS,
    DEFAULT_TIER_NAME,
    RUN_CYCLE_HOUR_UTC,
    SUPPORTED_RUN_CYCLES_UTC,
    assess_runs,
    build_coverage,
    deaccumulate_radiation,
    latest_required_publication,
    list_absent_run_days,
    load_raw_archive,
    required_steps,
    select_site,
    to_hourly_issue_frames,
    write_forecast_tier,
)


def compress_days(days: list) -> str:
    """Consecutive days as ranges, so a long gap reads as one entry"""
    if not days:
        return "-"
    days = sorted(pd.Timestamp(day) for day in days)
    ranges, run_start, previous = [], days[0], days[0]
    for day in days[1:]:
        if day - previous != pd.Timedelta(days=1):
            ranges.append((run_start, previous))
            run_start = day
        previous = day
    ranges.append((run_start, previous))
    return ", ".join(
        f"{a.date()}" if a == b else f"{a.date()}..{b.date()}" for a, b in ranges
    )


def main():
    """Builds the tier of every site and prints the coverage per site."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_dir", default=None,
                        help="raw AIFS archive: the downloaders' output directory or its product folder"
                             " (default: <data_root>/weather_downloads/raw,"
                             " or data/weather_downloads/raw without --data_root)")
    parser.add_argument("--weather_sites_csv", default=None,
                        help="site table of build_weather_sites.py (site, lat, lon)"
                             " (default: <data_root>/weather_downloads/weather_sites.csv,"
                             " or data/weather_downloads/weather_sites.csv without --data_root)")
    parser.add_argument("--output_dir", default=None,
                        help="directory of the tier files <tier_name>_tier_<lat>_<lon>.parquet"
                             " (default: <data_root>/aifs_tier, or data/aifs_tier without --data_root)")
    parser.add_argument("--run_cycle_hour_utc", type=int, choices=SUPPORTED_RUN_CYCLES_UTC,
                        default=RUN_CYCLE_HOUR_UTC, help="hour UTC of the AIFS run of D-1 that serves the issue day, "
                                                         "for example 12")
    parser.add_argument("--tier_name", default=DEFAULT_TIER_NAME,
                        help="file prefix of the tier, `<tier_name>_tier_<lat>_<lon>.parquet`")
    parser.add_argument("--archive_format", choices=ARCHIVE_FORMATS, default="benchmark",
                        help="weather_study: <YYYYMMDD>_<cycle>.parquet files with publication times")
    parser.add_argument("--start", default="2025-03-01", help="first issue day D0, inclusive")
    parser.add_argument("--end", default="2026-09-01", help="last issue day D0, exclusive")
    parser.add_argument("--raw_output", action="store_true",
                        help="skip the diurnal shape and the bias correction (the uncorrected tier)")
    parser.add_argument("--bias_window_days", type=int, default=30,
                        help="trailing days of the temperature bias offset")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; overrides BENCHMARK_DATA_ROOT")
    arguments = parser.parse_args()
    if arguments.data_root:
        set_data_root(arguments.data_root)
    arguments.raw_dir = arguments.raw_dir or str(pathlib.Path(arguments.data_root or "data") / "weather_downloads/raw")
    arguments.weather_sites_csv = arguments.weather_sites_csv or str(
        pathlib.Path(arguments.data_root or "data") / "weather_downloads/weather_sites.csv")
    arguments.output_dir = arguments.output_dir or str(pathlib.Path(arguments.data_root or "data") / "aifs_tier")

    cycle = arguments.run_cycle_hour_utc
    sites = pd.read_csv(arguments.weather_sites_csv)["site"].tolist()
    archive = load_raw_archive(arguments.raw_dir, cycle, arguments.archive_format)
    absent_run_days = list_absent_run_days(arguments.raw_dir)
    expected = len(pd.date_range(arguments.start, arguments.end, freq="D", inclusive="left"))
    print(f"archive: {archive['run_time'].nunique()} runs, {archive['site'].nunique()} sites, "
          f"{len(absent_run_days)} run days absent in the ECMWF archive; "
          f"{expected} issue days expected per site")

    rows = []
    for site in sites:
        raw = select_site(archive, site, cycle)
        shape, offsets = None, None
        if not arguments.raw_output:
            observed = load_analysis_weather_for_site(site)["temp"]
            shape = fit_diurnal_shape(observed, arguments.start)
        frames = to_hourly_issue_frames(raw, diurnal_shape=shape, run_cycle_hour_utc=cycle)
        if not arguments.raw_output:
            offsets = rolling_bias_by_issue(frames, observed, window_days=arguments.bias_window_days)
            frames = apply_bias_correction(frames, offsets)
        assessment = assess_runs(
            deaccumulate_radiation(raw, require_step_zero=required_steps(cycle)[0] == 0),
            run_cycle_hour_utc=cycle, latest_publication=latest_required_publication(raw, cycle))
        coverage = build_coverage(assessment, arguments.start, arguments.end, absent_run_days,
                                  run_cycle_hour_utc=cycle)
        parquet_path, _ = write_forecast_tier(site, frames, arguments.output_dir, coverage, arguments.tier_name)
        counts = coverage["status"].value_counts()
        gap_days = coverage.loc[coverage["status"] != "complete", "issue_day"].tolist()
        rows.append({
            "site": site,
            "present": int(counts.get("complete", 0)),
            "expected": expected,
            "incomplete": int(counts.get("incomplete", 0)),
            "absent_in_archive": int(counts.get("absent_in_archive", 0)),
            "not_fetched": int(counts.get("not_fetched", 0)),
            "not_public_at_issue": int(counts.get("not_public_at_issue", 0)),
            "gap_days": compress_days(gap_days),
            "rows": sum(len(frame) for frame in frames.values()),
            "diurnal_amplitude_k": round(float(shape.max() - shape.min()), 2) if shape is not None else None,
            "median_bias_k": round(float(offsets.median()), 2) if offsets is not None else None,
            "file": parquet_path.name,
        })
    table = pd.DataFrame(rows)
    with pd.option_context("display.max_colwidth", 80, "display.width", 250):
        print(table.drop(columns="file").to_string(index=False))
    print(f"written to {arguments.output_dir}: {len(rows)} sites")


if __name__ == "__main__":
    main()
