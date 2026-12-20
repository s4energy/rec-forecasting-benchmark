"""Evaluate chosen communities of the benchmark: the roster table (`roster.csv`) and lead-day table
(`lead_day_profile.csv`), with four interval methods, a common start and the breakdowns.

The paper runs it once per target with --output_dir `<scores_dir>/<target>/common_origins` (docs/reproduce_paper.md),
the layout the downstream entry points read. `score_benchmark.py` computes the same point estimates (same functions
on the same sample) for a quick summary, as in the README Quickstart.

Every estimate row also carries `ci_low_<m>` / `ci_high_<m>` for m in block_percentile, t, bca and two_way; `ci_low` /
`ci_high` are the two-way interval, the primary one. Only the cells of `--communities` are read, and a community
without every expected cell is refused.

Outputs under --output_dir: `failed_cells.csv`, `denominators.csv`, `scores.parquet`, `scores_seed_mean.parquet`,
`community_geomean.csv`, `weather_cost.csv`, `roster.csv` (tiers of --roster_tiers), `lead_day_profile.csv` (arms of
--lead_day_profile_arms), `common_sample_log.csv`, `summary.md`, `breakdown/*.csv` and `evaluation_provenance.json`.
With `--compare_to <reference output_dir>` also `window_sensitivity/*.csv`: every estimate against the reference run,
which must differ only in its common start (`rec_forecasting_benchmark/benchmark/scoring/evaluation_comparison.py`).
"""

import argparse
import logging
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import (breakdown, evaluation_comparison, evaluation_io, inference,
                                                         intervals, night_mask, scoring)
from rec_forecasting_benchmark.benchmark.run import data_loading, provenance_writer
from scripts.evaluation import score_benchmark
from rec_forecasting_benchmark.utils.cli_lists import check_choices, joined_list, split_list

LOGGER = logging.getLogger("evaluate_benchmark")

TARGETS = score_benchmark.TARGETS
STRATA_CSV = "outputs/generation_strata.csv"
INTERVAL_KEYS = dict(weather_cost=["target", "arm", "lead_day"], roster=["target", "arm"],
                     lead_day_profile=["target", "arm", "tier", "contrast"])


def parse_arm_windows(settings: list[str]) -> dict[str, str]:
    """Turns the repeated `--arm_window ARM=WINDOW` settings into {arm: window}; refuses malformed or repeated arms."""
    arm_windows = {}
    for setting in settings:
        arm, separator, window = setting.partition("=")
        if not separator or not arm or not window:
            raise ValueError(f"--arm_window must be ARM=WINDOW, got {setting!r}")
        if arm in arm_windows:
            raise ValueError(f"--arm_window names the arm {arm!r} twice")
        arm_windows[arm] = window
    return arm_windows


def parse_arguments(argv):
    """Parses and normalises the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions_dir", default="outputs/predictions",
                        help="predictions root with one grid-hash directory, or that grid-hash directory")
    parser.add_argument("--admitted_csv", default="outputs/admitted_communities.csv",
                        help="admission table of build_admitted_communities.py")
    parser.add_argument("--generation_strata_csv", default=STRATA_CSV,
                        help="generation stratum per community (build_admitted_communities.py)")
    parser.add_argument("--output_dir", required=True,
                        help="directory of the evaluation; the downstream entry points read "
                             "<scores_dir>/<target>/common_origins")
    parser.add_argument("--denominators_csv", default=None,
                        help="frozen denominator table; computed from the community series when omitted")
    parser.add_argument("--control_arm", default="seasonal_naive_168",
                        help="arm every ratio is taken against (default: the weekly seasonal naive)")
    parser.add_argument("--roster_window", required=True, help="training window of the roster cells, e.g. 26w")
    parser.add_argument("--control_window", default=None,
                        help="training window of the control arm's cells (default: --roster_window); every other "
                             "arm is read at --roster_window")
    parser.add_argument("--arm_window", action="append", default=[], metavar="ARM=WINDOW",
                        help="read this non-control arm at WINDOW instead of --roster_window (repeatable); its cells "
                             "join the common sample under the roster window")
    parser.add_argument("--arms", nargs="+", required=True, help="the roster, control included")
    parser.add_argument("--tiers", nargs="+", default=[inference.ANALYSIS_TIER, inference.FORECAST_TIER],
                        help="weather tiers read")
    parser.add_argument("--targets", nargs="+", default=list(TARGETS),
                        help=f"targets to read and evaluate, out of {list(TARGETS)}; a consumption-only arm needs "
                             "--targets consumption")
    parser.add_argument("--roster_tiers", nargs="+", default=[inference.FORECAST_TIER],
                        help="tiers of roster.csv (default: the forecast tier only); each must be in --tiers")
    parser.add_argument("--lead_day_profile_arms", nargs="+", default=None,
                        help="arms of lead_day_profile.csv (default: the control arm only); each must be in --arms")
    parser.add_argument("--normalisation", default=scoring.RAW_NORMALISATION, help="normalisation of the cells read")
    parser.add_argument("--communities", nargs="+", required=True,
                        help="community ids, space or comma separated; only these are read")
    parser.add_argument("--common_start", required=True,
                        help="first origin, inclusive: none | auto (latest first origin of the control arm's "
                             "roster-window cells) | "
                             "YYYY-MM-DD (origin day, 00:00 Europe/Vienna)")
    parser.add_argument("--interval_methods", nargs="+", default=list(intervals.METHODS),
                        help="interval methods of intervals.py")
    parser.add_argument("--n_resamples", type=int, default=2000, help="bootstrap resamples per interval")
    parser.add_argument("--seed", type=int, default=inference.BOOTSTRAP_SEED, help="seed of the bootstrap draws")
    parser.add_argument("--daylight_zenith_limit", type=float, default=None,
                        help="generation only: score the hours whose centre (stored stamp + 30 min) has a solar zenith "
                             "below this many degrees; the sample is fixed on all hours first (default: all hours)")
    parser.add_argument("--sites_csv", default=None,
                        help="sites table (community_code, latitude, longitude), read for --daylight_zenith_limit; "
                             "default: <data root>/sites.csv")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md (denominators without --denominators_csv, daylight "
                             "mask); overrides BENCHMARK_DATA_ROOT")
    parser.add_argument("--exclude_origins_csv", default=None,
                        help="CSV with community_id, origin: origins left out of every cell (sensitivity runs)")
    parser.add_argument("--compare_to", default=None,
                        help="output directory of an evaluate_benchmark.py run differing only in --common_start; "
                             "writes window_sensitivity/")
    arguments = parser.parse_args(argv)
    arguments.communities = joined_list(arguments.communities)
    if arguments.control_window is None:
        arguments.control_window = arguments.roster_window
    arguments.arm_windows = parse_arm_windows(arguments.arm_window)
    arguments.arms = split_list(arguments.arms)
    arguments.tiers = split_list(arguments.tiers)
    arguments.targets = check_choices("--targets", split_list(arguments.targets), TARGETS)
    arguments.roster_tiers = split_list(arguments.roster_tiers)
    if arguments.lead_day_profile_arms is not None:
        arguments.lead_day_profile_arms = split_list(arguments.lead_day_profile_arms)
    arguments.interval_methods = split_list(arguments.interval_methods)
    arguments.communities = evaluation_io.parse_communities(arguments.communities)
    return arguments


def read_selected_predictions(arguments) -> tuple[list[pd.DataFrame], int]:
    """Reads the cells of the chosen communities, arms and tiers through the cell index; returns the frames, with
    arms read at another window relabelled to the roster window, and the number of cells read."""
    grid_dir = score_benchmark.resolve_predictions_dir(arguments.predictions_dir)
    index_path = grid_dir / score_benchmark.CELL_INDEX_FILE
    if not index_path.is_file():
        raise FileNotFoundError(f"{index_path} is missing; the communities are selected through the cell index")
    selected = evaluation_io.select_community_cells(
        pd.read_csv(index_path), arguments.communities, arguments.arms, arguments.tiers, arguments.roster_window,
        arguments.normalisation, grid_dir, targets=arguments.targets, control_arm=arguments.control_arm,
        control_window=arguments.control_window, arm_windows=arguments.arm_windows)
    frames = score_benchmark.read_indexed_predictions(grid_dir, selected)
    window_of_arm = evaluation_io.arm_window_mapping(
        arguments.arms, arguments.roster_window, arguments.control_arm, arguments.control_window,
        arguments.arm_windows)
    frames = evaluation_io.align_arm_windows(frames, window_of_arm, arguments.roster_window)
    return frames, int(len(selected))


def main(argv: list[str] | None = None) -> int:
    """Evaluates the chosen communities and writes the tables, breakdowns and summary.md; returns the exit code."""
    arguments = parse_arguments(argv)
    if arguments.data_root:
        data_loading.set_data_root(arguments.data_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = pathlib.Path(arguments.output_dir)
    arms = list(arguments.arms)
    if arguments.control_arm not in arms:
        raise ValueError(f"the control arm {arguments.control_arm!r} is not in --arms {arms}")
    evaluation_io.arm_window_mapping(arms, arguments.roster_window, arguments.control_arm, arguments.control_window,
                                     arguments.arm_windows)
    if arguments.daylight_zenith_limit is not None and "consumption" in arguments.targets:
        raise ValueError("--daylight_zenith_limit is defined for generation only; "
                         f"--targets {arguments.targets} contains consumption")
    if arguments.lead_day_profile_arms is None:
        arguments.lead_day_profile_arms = [arguments.control_arm]
    outside_tiers = [tier for tier in arguments.roster_tiers if tier not in arguments.tiers]
    if outside_tiers:
        raise ValueError(f"--roster_tiers {outside_tiers} are not in --tiers {arguments.tiers}")
    outside_arms = [arm for arm in arguments.lead_day_profile_arms if arm not in arms]
    if outside_arms:
        raise ValueError(f"--lead_day_profile_arms {outside_arms} are not in --arms {arms}")
    if arguments.compare_to is not None:
        planned = dict(communities=arguments.communities, arms=arms, tiers=arguments.tiers,
                       control_arm=arguments.control_arm, roster_window=arguments.roster_window,
                       control_window=arguments.control_window, arm_windows=arguments.arm_windows,
                       daylight_zenith_limit=arguments.daylight_zenith_limit,
                       targets=arguments.targets, normalisation=arguments.normalisation,
                       predictions_dir=str(arguments.predictions_dir),
                       n_resamples=arguments.n_resamples, seed=arguments.seed,
                       interval_methods=arguments.interval_methods, roster_tiers=arguments.roster_tiers,
                       lead_day_profile_arms=arguments.lead_day_profile_arms)
        evaluation_comparison.check_comparable(
            evaluation_comparison.read_provenance(pathlib.Path(arguments.compare_to)), planned)
    try:
        frames, n_cells_read = read_selected_predictions(arguments)
    except evaluation_io.CommunityCoverageError as error:
        LOGGER.error("%s", error)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    admitted = pd.read_csv(arguments.admitted_csv)
    admitted = admitted[admitted.community_id.isin(arguments.communities)]
    block_ids = score_benchmark.load_block_ids(admitted)

    common_start = evaluation_io.resolve_common_start(
        arguments.common_start, frames, arguments.control_arm, arguments.roster_window, arguments.normalisation)
    frames = evaluation_io.restrict_to_start(frames, common_start)
    if arguments.exclude_origins_csv is not None:
        excluded_origins = pd.read_csv(arguments.exclude_origins_csv)
        frames = evaluation_io.exclude_origins(frames, excluded_origins)
        LOGGER.info("excluded %d (community_id, origin) pairs from %s", len(excluded_origins),
                    arguments.exclude_origins_csv)
    LOGGER.info("common start %s", common_start)

    failed_shares = scoring.failed_cell_shares(frames)
    failed_shares.to_csv(out_dir / "failed_cells.csv", index=False)
    origin_stats = scoring.origin_statistics(frames)
    if origin_stats.empty:
        LOGGER.error("no scorable rows: every truth is null or the tables are empty")
        return 1
    if arguments.daylight_zenith_limit is not None:
        # daylight mask: the sample stays the all-hours one; the mask may only cut hours, never an origin or lead day
        daylight = night_mask.DaylightFilter(night_mask.load_sites(arguments.sites_csv), arguments.daylight_zenith_limit)
        for position in range(len(frames)):
            frames[position] = daylight(frames[position])
        masked_stats = scoring.origin_statistics(frames)
        try:
            night_mask.check_same_sample_cells(origin_stats[origin_stats[scoring.FAILED_HOURS_COLUMN] == 0],
                                               masked_stats[masked_stats[scoring.FAILED_HOURS_COLUMN] == 0])
        except night_mask.MaskChangedTheSample as error:
            LOGGER.error("%s", error)
            return 5
        origin_stats = masked_stats
    community_targets = [tuple(row)
                         for row in origin_stats[["community_id", "target"]].drop_duplicates().itertuples(index=False)]
    denominators = score_benchmark.load_denominators(community_targets, arguments.denominators_csv)
    denominators.to_csv(out_dir / "denominators.csv", index=False)

    sample_log = []
    # an arm over the failed-cell threshold leaves its target's family, so its failures remove no origin of the others
    excluded_by_target = {target: scoring.arms_over_failure_threshold(failed_shares, target)
                          for target in origin_stats.target.unique()}
    control_report = {}
    control_sample, removed_control = scoring.common_sample(
        origin_stats, sorted(origin_stats.arm.unique()), "control", arguments.control_arm, tiers=arguments.tiers,
        excluded_arms=excluded_by_target, report=control_report)
    sample_log.append(dict(level="control", target="all", arms=arguments.control_arm,
                           removed_keys=removed_control, **control_report, kept_keys=len(
                               control_sample[["community_id", "target", "window", "origin"]].drop_duplicates())))
    scores = scoring.pool_scores(control_sample, denominators)
    scores.to_parquet(out_dir / "scores.parquet", index=False)
    scores_seed_mean = scoring.seed_mean(scores)
    scores_seed_mean.to_parquet(out_dir / "scores_seed_mean.parquet", index=False)

    # every table stands on the per-target intersection sample: the origins all arms of the family scored, none failed
    per_target, intersections = {}, {}
    for target in arguments.targets:
        target_stats = origin_stats[(origin_stats.target == target) & (origin_stats.window == arguments.roster_window)]
        if scoring.NORMALISATION_COLUMN in target_stats.columns:
            target_stats = target_stats[target_stats[scoring.NORMALISATION_COLUMN] == arguments.normalisation]
        if target_stats.empty:
            continue
        family_arms = [arm for arm in arms if arm not in excluded_by_target.get(target, [])]
        intersection_report = {}
        intersection, removed = scoring.common_sample(target_stats, family_arms, "intersection",
                                                      arguments.control_arm, tiers=arguments.tiers,
                                                      report=intersection_report)
        sample_log.append(dict(level="intersection", target=target, arms=" ".join(family_arms),
                               removed_keys=removed, **intersection_report, kept_keys=len(
                                   intersection[["community_id", "target", "window", "origin"]].drop_duplicates())))
        intersections[target] = intersection
        per_target[target] = score_benchmark.reportable_subset(
            scoring.seed_mean(scoring.pool_scores(intersection, denominators)), admitted, denominators)

    family = pd.concat(per_target.values(), ignore_index=True) if per_target else pd.DataFrame()
    if family.empty:
        LOGGER.error("no arm family survived the common sample; nothing to estimate")
        return 1
    geomean = scoring.aggregate_across_communities(family)
    geomean.to_csv(out_dir / "community_geomean.csv", index=False)

    targets = tuple(per_target)
    weather_cost = inference.weather_cost_table(family, block_ids, arms=arms, targets=targets,
                                                control_arm=arguments.control_arm)
    roster = pd.concat([inference.roster_table(family, block_ids, control_arm=arguments.control_arm,
                                               targets=targets, level=inference.LEVEL_24_72H, tier=tier)
                        for tier in arguments.roster_tiers], ignore_index=True)
    profile = pd.concat([inference.lead_day_profile(family, block_ids, profile_arm, tier, targets=targets)
                         for profile_arm in arguments.lead_day_profile_arms for tier in arguments.tiers],
                        ignore_index=True)

    specs = intervals.contrast_specs(family, arms, targets, arguments.control_arm, arguments.tiers,
                                     roster_tiers=arguments.roster_tiers,
                                     profile_arms=arguments.lead_day_profile_arms)
    week_sums = {target: intervals.WeekSums(intersections[target]) for target in targets}
    tables = dict(weather_cost=weather_cost, roster=roster, lead_day_profile=profile)
    for name, table in tables.items():
        tables[name] = intervals.interval_columns(table, specs[name], block_ids, arguments.interval_methods,
                                                  arguments.n_resamples, arguments.seed, week_sums)
    tables["weather_cost"].to_csv(out_dir / "weather_cost.csv", index=False)
    tables["roster"].to_csv(out_dir / "roster.csv", index=False)
    tables["lead_day_profile"].to_csv(out_dir / "lead_day_profile.csv", index=False)
    pd.DataFrame(sample_log).to_csv(out_dir / "common_sample_log.csv", index=False)

    breakdown_dir = out_dir / "breakdown"
    breakdown_dir.mkdir(exist_ok=True)
    strata = pd.read_csv(arguments.generation_strata_csv)
    all_intersections = pd.concat(intersections.values(), ignore_index=True)
    for name, table in breakdown.build_breakdowns(family, all_intersections, strata, arguments.control_arm).items():
        table.to_csv(breakdown_dir / name, index=False)

    provenance = provenance_writer.write_sidecar(
        out_dir / "evaluation_provenance.json", argv=list(argv if argv is not None else sys.argv[1:]),
        communities=arguments.communities,
        common_start=None if common_start is None else common_start.isoformat(),
        common_start_setting=arguments.common_start, n_resamples=arguments.n_resamples, seed=arguments.seed,
        interval_methods=arguments.interval_methods, predictions_dir=str(arguments.predictions_dir),
        n_cells_read=n_cells_read, roster_window=arguments.roster_window,
        control_window=arguments.control_window, arm_windows=arguments.arm_windows,
        daylight_zenith_limit=arguments.daylight_zenith_limit,
        sites_csv=None if arguments.daylight_zenith_limit is None else str(arguments.sites_csv),
        hour_centre_offset_minutes=(None if arguments.daylight_zenith_limit is None
                                    else int(night_mask.HOUR_CENTRE_OFFSET.total_seconds() // 60)), arms=arms, tiers=arguments.tiers,
        targets=arguments.targets, roster_tiers=arguments.roster_tiers,
        lead_day_profile_arms=arguments.lead_day_profile_arms, control_arm=arguments.control_arm, normalisation=arguments.normalisation,
        two_way_dropped_community_draws=int(tables_dropped(tables)), compared_to=arguments.compare_to,
        excluded_origins_csv=arguments.exclude_origins_csv)

    comparison_sections = []
    if arguments.compare_to is not None:
        comparison = evaluation_comparison.compare_runs(pathlib.Path(arguments.compare_to), out_dir)
        comparison_dir = out_dir / "window_sensitivity"
        comparison_dir.mkdir(exist_ok=True)
        for name, table in comparison.items():
            table.to_csv(comparison_dir / f"{name}.csv", index=False)
        comparison_sections = ["## Window sensitivity against the reference run\n",
                               score_benchmark.markdown_table(comparison["window_sensitivity_summary"]),
                               score_benchmark.markdown_table(comparison["window_sensitivity_samples"])]

    control_window_note = ("" if arguments.control_window == arguments.roster_window
                           else f", control window `{arguments.control_window}`")
    arm_window_note = "".join(f", `{arm}` window `{window}`" for arm, window in arguments.arm_windows.items()
                            if window != arguments.roster_window)
    daylight_lines = ([] if arguments.daylight_zenith_limit is None else [
        f"daylight hours only (zenith < {arguments.daylight_zenith_limit:g}° at stamp + 30 min); MASE columns = "
        "daylight MAE / all-hours denominator, only ratio columns are comparable\n"])
    roster_heading = ("## Roster: every arm against the control, forecast tier, lead hours 24-71\n"
                      if arguments.roster_tiers == [inference.FORECAST_TIER] else
                      f"## Roster: every arm against the control, tiers {arguments.roster_tiers}, lead hours 24-71\n")
    sections = [
        "# Benchmark evaluation\n",
        f"predictions: `{arguments.predictions_dir}`, communities {arguments.communities}, common start "
        f"`{provenance['common_start']}`, control `{arguments.control_arm}`, roster window "
        f"`{arguments.roster_window}`{control_window_note}{arm_window_note}, normalisation `{arguments.normalisation}`, tiers {arguments.tiers}, "
        f"arms {arms}\n",
        f"intervals: primary `{tables['weather_cost'].interval_primary.iloc[0]}`, methods "
        f"{arguments.interval_methods}, {arguments.n_resamples} resamples (block_percentile: "
        f"{inference.BOOTSTRAP_RESAMPLES}), seed {arguments.seed}\n",
        *daylight_lines,
        "## Failed cells\n", score_benchmark.markdown_table(failed_shares),
        "## Common sample\n", score_benchmark.markdown_table(pd.DataFrame(sample_log)),
        "## Geometric mean MASE across communities\n",
        score_benchmark.markdown_table(geomean[geomean.lead_day.isin([inference.LEVEL_72H, inference.LEVEL_24_72H])]),
        "## What forecast weather costs (aifs against analysis)\n", score_benchmark.markdown_table(tables["weather_cost"]),
        roster_heading,
        score_benchmark.markdown_table(tables["roster"]),
        "## Error against forecast age\n", score_benchmark.markdown_table(tables["lead_day_profile"]),
        *comparison_sections,
    ]
    (out_dir / "summary.md").write_text("\n".join(sections))
    LOGGER.info("written %s", out_dir)
    return 0


def tables_dropped(tables: dict) -> int:
    """Total of `two_way_dropped_community_draws` over the estimate tables that carry the column."""
    return int(sum(table["two_way_dropped_community_draws"].sum() for table in tables.values()
                   if "two_way_dropped_community_draws" in table.columns))


if __name__ == "__main__":
    sys.exit(main())
