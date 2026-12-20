"""Compares the forecast-weather products against INCA: the paper's AIFS tier and the four open NWP products,
processed like the paper's tier.

Arms (all hourly, lead hours 24-71 of the benchmark horizon, issue 03:00 local):
  aifs_paper_12z   the paper's tier files (12z AIFS of D-1), read as written
  aifs_single, ifs_hres, gefs_mean, gfs   newest run public by the issue, built by `forecast_weather_choice`
Temperature in two variants: `postprocessed` (diurnal envelope + 30-day bias) and `raw` (linear, no offset);
radiation has no post-processing, so one variant.

Outputs in --output_dir: scores.csv, ratios.csv, counts.csv, runs_chosen.csv, gap_fill_dependence.csv,
reproduction_check.csv, summary.md, provenance.json.

    PYTHONPATH=src python src/scripts/weather/compare_forecast_weather_products.py --data_root data \
        --output_dir <dir> [--end 2025-04-01]
"""

import argparse
import logging
import pathlib
import time

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run.data_loading import (load_analysis_weather_for_site, set_data_root,
                                                                  under_data_root)
from rec_forecasting_benchmark.benchmark.run.forecast_postprocessing import fit_diurnal_shape, rolling_bias_by_issue
from rec_forecasting_benchmark.benchmark.communities.community_profile import markdown_table
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.weather_study import forecast_weather_choice as choice
from rec_forecasting_benchmark.utils.cli_lists import split_list

LOGGER = logging.getLogger("compare_forecast_weather_products")
PAPER_ARM = "aifs_paper_12z"
REFERENCE = f"{PAPER_ARM}|postprocessed"
STRATA = ["lead_day", "season", "model_period"]


def admitted_sites(admitted_csv: pathlib.Path, community_sites_csv: pathlib.Path) -> pd.DataFrame:
    """Distinct coordinates of the communities admitted for either target: `site`, `lat`, `lon` and the
    space-separated `community_ids` sharing the site; raises ValueError when an admitted community has no site."""
    admitted = pd.read_csv(admitted_csv)
    communities = admitted.loc[admitted["admitted_consumption"] | admitted["admitted_generation"], "community_id"]
    sites = pd.read_csv(community_sites_csv)
    sites = sites[sites["community_id"].isin(communities)]
    if sites["community_id"].nunique() != len(communities):
        raise ValueError("an admitted community has no coordinate")
    return sites.groupby("site").agg(lat=("lat", "first"), lon=("lon", "first"),
                                     community_ids=("community_id",
                                                    lambda ids: " ".join(map(str, sorted(ids))))).reset_index()


def thin_issues(offsets: pd.Series) -> set:
    """Issues `rolling_bias_by_issue` left uncorrected (offset exactly 0.0: fewer than the minimum pairs)"""
    return set(offsets.index[offsets == 0.0])


def score_table(long: pd.DataFrame, reference: pd.DataFrame, arms: list[str], excluded_temperature: set,
                daylight: pd.DataFrame, table: str, n_resamples: int) -> tuple[list, list, list]:
    """Scores, MAE ratios to the reference arm and sample counts of one table.

    Temperature is scored for the `postprocessed` and `raw` variant of every arm (without the (site, issue) pairs in
    `excluded_temperature`), radiation for the `postprocessed` variant on daylight hours only; both hourly and on
    six-hour windows, overall and per stratum (lead day, season, model period), on the pairs all arms share.
    Block-bootstrap ratios need at least 10 blocks in the subset.

    Returns:
        Lists of row dicts: scores, ratios, counts.
    """
    scores, ratios, counts = [], [], []
    temperature_arms = [f"{arm}|{variant}" for arm in arms for variant in ("postprocessed", "raw")]
    radiation_arms = [f"{arm}|postprocessed" for arm in arms]
    for variable, variable_arms in (("temp", temperature_arms), ("grad", radiation_arms)):
        frame = long
        if variable == "temp" and excluded_temperature:
            keys = pd.MultiIndex.from_frame(frame[["site", "issue_time"]])
            frame = frame[~keys.isin(list(excluded_temperature))]
        pairs = choice.common_pairs(frame, reference, variable, variable_arms)
        pairs = pairs.merge(daylight, on=["site", "time"], how="left")
        for level in ("hourly", "6h"):
            if level == "hourly":
                level_pairs = pairs[pairs["daylight"]] if variable == "grad" else pairs
            else:
                windows = choice.six_hour_windows(pairs)
                daylight_hours = pairs.assign(daylight=pairs["daylight"].astype(int)).assign(
                    window_end=(pairs["time"] + pd.Timedelta(hours=5)).dt.floor("6h")).groupby(
                    ["arm", "site", "issue_time", "window_end"])["daylight"].sum().rename("daylight_hours").reset_index()
                windows = windows.merge(daylight_hours.rename(columns={"window_end": "time"}),
                                        on=["arm", "site", "issue_time", "time"])
                level_pairs = windows[windows["daylight_hours"] > 0] if variable == "grad" else windows
            level_pairs = choice.add_strata(level_pairs)
            reference_arm = REFERENCE if REFERENCE in variable_arms else variable_arms[0]
            groups = [("all", None)] + [(name, name) for name in STRATA]
            for stratum_name, column in groups:
                values = [("all", level_pairs)] if column is None else list(level_pairs.groupby(column))
                for stratum_value, subset in values:
                    labels = dict(table=table, variable=variable, level=level, stratum=stratum_name,
                                  stratum_value=stratum_value)
                    point = choice.point_scores(subset, ["arm"])
                    scores.extend({**labels, **row} for row in point.to_dict("records"))
                    if subset["block"].nunique() >= 10:
                        ratio = choice.block_bootstrap_ratios(subset, reference_arm, n_resamples)
                        ratios.extend({**labels, **row} for row in ratio.to_dict("records"))
        counts.append(dict(table=table, variable=variable, arms=len(variable_arms),
                           n_per_arm=int(len(pairs) / len(variable_arms)),
                           sites=pairs["site"].nunique(), issues=pairs["issue_time"].nunique(),
                           excluded_site_issues_thin_bias=len(excluded_temperature) if variable == "temp" else 0))
    return scores, ratios, counts


def main():
    """Builds the product tiers, scores them against INCA and writes the comparison tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2025-03-01", help="first issue day scored, inclusive")
    parser.add_argument("--end", default="2026-09-01", help="last issue day scored, exclusive")
    parser.add_argument("--warmup_days", type=int, default=40, help="frames built before --start for the bias")
    parser.add_argument("--diurnal_fit_end", default="2025-03-01",
                        help="first day excluded from the fit of the diurnal temperature shape; "
                             "build_aifs_forecast_tier.py uses its --start (default 2025-03-01)")
    parser.add_argument("--raw_dir", default=None,
                        help="weather-study archive root with one folder per product "
                             "(written by download_weather_study_nwp.py; default: <data_root>/weather_downloads/raw, "
                             "or data/weather_downloads/raw without --data_root)")
    parser.add_argument("--tier_dir", default=None,
                        help="the paper's forecast tier (aifs_tier_*.parquet); default <data root>/aifs_tier")
    parser.add_argument("--tier_raw_dir", default=None,
                        help="uncorrected tier (build_aifs_forecast_tier.py --raw_output "
                             "--output_dir data/aifs_tier_raw); default <data root>/aifs_tier_raw")
    parser.add_argument("--inca_dir", default=None,
                        help="INCA analysis files inca_<lat>_<lon>.parquet, read for the bias correction and the "
                             "scoring; default <data root>/inca")
    parser.add_argument("--admitted_csv", default="outputs/admitted_communities.csv",
                        help="admission table of build_admitted_communities.py; its admitted communities are scored")
    parser.add_argument("--community_sites_csv", default=None,
                        help="community_id -> site table written by build_weather_sites.py"
                             " (default: <data_root>/weather_downloads/community_sites.csv,"
                             " or data/weather_downloads/community_sites.csv without --data_root)")
    parser.add_argument("--products", nargs="+", default=list(choice.LATEST_PUBLIC_PRODUCTS),
                        help="products of the weather-study archive to compare")
    parser.add_argument("--n_resamples", type=int, default=2000, help="block-bootstrap resamples of the ratios")
    parser.add_argument("--output_dir", required=True, help="new directory for the outputs")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md (default of --inca_dir, --tier_dir and "
                             "--tier_raw_dir); overrides BENCHMARK_DATA_ROOT")
    arguments = parser.parse_args()
    arguments.products = split_list(arguments.products)
    if arguments.data_root:
        set_data_root(arguments.data_root)
    arguments.raw_dir = arguments.raw_dir or str(pathlib.Path(arguments.data_root or "data") / "weather_downloads/raw")
    arguments.community_sites_csv = arguments.community_sites_csv or str(
        pathlib.Path(arguments.data_root or "data") / "weather_downloads/community_sites.csv")
    arguments.inca_dir = str(under_data_root(arguments.inca_dir or "inca"))
    arguments.tier_dir = str(under_data_root(arguments.tier_dir or "aifs_tier"))
    arguments.tier_raw_dir = str(under_data_root(arguments.tier_raw_dir or "aifs_tier_raw"))
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    started = time.time()

    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    start, end = pd.Timestamp(arguments.start), pd.Timestamp(arguments.end)
    built_from = start - pd.Timedelta(days=arguments.warmup_days)
    issue_days_built = pd.date_range(built_from, end, freq="D", inclusive="left")
    issue_window = (choice.issue_time_of_day(start), choice.issue_time_of_day(end))

    sites = admitted_sites(pathlib.Path(arguments.admitted_csv), pathlib.Path(arguments.community_sites_csv))
    study_names = [site.replace(",", "_") for site in sites["site"]]
    raw = {product: choice.load_product_raw(pathlib.Path(arguments.raw_dir), product, study_names,
                                            built_from - pd.Timedelta(days=2), end)
           for product in arguments.products}
    print(f"{len(sites)} sites; products {list(raw)}; loaded in {time.time() - started:.0f} s", flush=True)

    long_pieces, references, daylight_pieces = [], [], []
    runs, leak, reproduction = [], [], []
    excluded_main = set()
    for site in sites.itertuples():
        site_started = time.time()
        stem = f"{site.lat:.4f}_{site.lon:.4f}"
        sky = choice.ClearSky(site.site, built_from - pd.Timedelta(days=2), end + pd.Timedelta(days=4))
        observed = load_analysis_weather_for_site(site.site, inca_root=pathlib.Path(arguments.inca_dir))["temp"]
        shape = fit_diurnal_shape(observed, arguments.diurnal_fit_end)
        reference = choice.inca_reference(pathlib.Path(arguments.inca_dir) / f"inca_{stem}.parquet")
        reference = reference.reset_index().assign(site=site.site)
        references.append(reference)
        daylight_pieces.append(pd.DataFrame({"site": site.site, "time": reference["time"],
                                             "daylight": choice.daylight_at(reference["time"], site.lat, site.lon)}))

        site_frames = {}
        tier_pp = choice.tier_file_frames(pathlib.Path(arguments.tier_dir) / f"aifs_tier_{stem}.parquet")
        tier_raw = choice.tier_file_frames(pathlib.Path(arguments.tier_raw_dir) / f"aifs_tier_{stem}.parquet")
        site_frames[PAPER_ARM] = (tier_pp, tier_raw)
        thin = {PAPER_ARM: thin_issues(rolling_bias_by_issue(tier_pp, observed))}

        for product, product_raw in raw.items():
            raw_site = product_raw[product_raw["site"] == site.site.replace(",", "_")]
            frames_raw, log = choice.product_issue_frames(raw_site, product, issue_days_built, sky, None)
            frames_shaped, _ = choice.product_issue_frames(raw_site, product, issue_days_built, sky, shape)
            frames_pp, offsets = choice.bias_corrected(frames_shaped, observed)
            site_frames[product] = (frames_pp, frames_raw)
            thin[product] = thin_issues(offsets)
            runs.append(log.assign(site=site.site, product=product))
            if product == "aifs_single":
                aifs18 = pathlib.Path(arguments.tier_dir) / f"aifs18_tier_{stem}.parquet"
                if aifs18.exists():
                    written = choice.tier_file_frames(aifs18)
                    common = [issue for issue in frames_pp if issue in written and issue >= issue_window[0]]
                    for variable in ("temp", "grad"):
                        differences = [np.nanmax(np.abs(frames_pp[issue][variable].to_numpy()
                                                        - written[issue][variable].reindex(frames_pp[issue].index).to_numpy()))
                                       for issue in common]
                        reproduction.append(dict(site=site.site, variable=variable, issues=len(common),
                                                 max_abs_difference=float(np.max(differences)) if differences else np.nan))


        for arm, (frames_pp, frames_raw) in site_frames.items():
            for variant, frames in (("postprocessed", frames_pp), ("raw", frames_raw)):
                kept = {issue: frame for issue, frame in frames.items() if issue_window[0] <= issue < issue_window[1]}
                long_pieces.append(choice.frames_to_long(kept, f"{arm}|{variant}", site.site))
        thin = {arm: {issue for issue in issues if issue_window[0] <= issue < issue_window[1]} for arm, issues in thin.items()}
        main_arms = [PAPER_ARM, *raw]
        excluded_main |= {(site.site, issue) for arm in main_arms for issue in thin[arm]}

        issue_times = [choice.issue_time_of_day(day) for day in pd.date_range(start, end, freq="D", inclusive="left")]
        raw_temperature = reference.set_index("time")["temp"]
        dependence = choice.gap_fill_dependence(raw_temperature, issue_times, site.lat, site.lon)
        leak.append(dependence.assign(site=site.site))
        print(f"{site.site}: {time.time() - site_started:.0f} s", flush=True)

    long = pd.concat(long_pieces, ignore_index=True)
    long["issue_time"] = pd.to_datetime(long["issue_time"], utc=True)
    long["time"] = pd.to_datetime(long["time"], utc=True)
    reference = pd.concat(references, ignore_index=True)
    daylight = pd.concat(daylight_pieces, ignore_index=True)

    scores, ratios, counts = score_table(long, reference, [PAPER_ARM, *raw], excluded_main, daylight, "main",
                                         arguments.n_resamples)

    pd.DataFrame(scores).to_csv(out_dir / "scores.csv", index=False)
    pd.DataFrame(ratios).to_csv(out_dir / "ratios.csv", index=False)
    pd.DataFrame(counts).to_csv(out_dir / "counts.csv", index=False)
    runs_frame = pd.concat(runs, ignore_index=True)
    runs_frame["run_hour_utc"] = pd.to_datetime(runs_frame["run_time"], utc=True).dt.hour
    runs_frame.to_csv(out_dir / "runs_chosen.csv", index=False)
    leak_frame = pd.concat(leak, ignore_index=True)
    leak_frame.to_csv(out_dir / "gap_fill_dependence.csv", index=False)
    pd.DataFrame(reproduction).to_csv(out_dir / "reproduction_check.csv", index=False)

    write_summary(out_dir, pd.DataFrame(scores), pd.DataFrame(ratios), pd.DataFrame(counts), runs_frame,
                  leak_frame, pd.DataFrame(reproduction))
    write_sidecar(out_dir / "provenance.json", entrypoint=__file__, arguments=vars(arguments),
                  sites=sites["site"].tolist(), analysis="forecast weather product comparison",
                  runtime_seconds=round(time.time() - started))
    print(f"written to {out_dir} in {time.time() - started:.0f} s")


def write_summary(out_dir, scores, ratios, counts, runs, leak, reproduction):
    """Writes `summary.md`: sample counts, the overall scores with ratios per table, variable and level, the runs
    chosen per issue, the gap-fill dependence and the aifs18 reproduction check."""
    lines = ["# Forecast weather products vs INCA (lead hours 24-71)", ""]
    lines += ["## Samples", "", markdown_table(counts), ""]
    for table in scores["table"].unique():
        for variable in ("grad", "temp"):
            for level in ("6h", "hourly"):
                head = scores[(scores["table"] == table) & (scores["variable"] == variable)
                              & (scores["level"] == level) & (scores["stratum"] == "all")]
                ratio = ratios[(ratios["table"] == table) & (ratios["variable"] == variable)
                               & (ratios["level"] == level) & (ratios["stratum"] == "all")]
                merged = head.merge(ratio[["arm", "mae_ratio", "mae_ratio_low", "mae_ratio_high"]], on="arm", how="left")
                merged = merged[["arm", "n", "bias", "mae", "rmse", "mae_ratio", "mae_ratio_low", "mae_ratio_high"]]
                lines += [f"## {table} · {variable} · {level}", "", markdown_table(merged.sort_values("mae").round(3)), ""]
    status = runs.groupby(["product", "status"]).size().unstack(fill_value=0)
    hours = runs[runs["status"] == "complete"].groupby(["product", "run_hour_utc"]).size().unstack(fill_value=0)
    lines += ["## Runs chosen per issue (all built issues incl. warm-up)", "", markdown_table(status.reset_index()), "",
              markdown_table(hours.rename(columns=str).reset_index()), ""]
    lines += ["## Gap-fill dependence of the bias input (temperature, offset window 30 d before each issue)", "",
              f"issues x sites checked: {len(leak)}; with any differing hour: {int((leak['differing_hours'] > 0).sum())}; "
              f"max abs difference: {leak['max_abs_difference'].max():.6f} K", ""]
    if len(reproduction):
        lines += ["## aifs_single (newest public run) against the written aifs18 tier (18 UTC only; differs in the bias offset after fallback days)", "", markdown_table(reproduction), ""]
    (out_dir / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
