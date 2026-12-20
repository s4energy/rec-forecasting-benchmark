"""Score the benchmark prediction tables and write a quick summary of the effect estimates (README Quickstart).

The roster and lead-day tables of the evaluation come from `evaluate_benchmark.py` (one run per target, written to
`<scores_dir>/<target>/common_origins/`, the layout the downstream entry points read). This script computes the
same point estimates with one interval method (block percentile) and writes them flat into --output_dir.

Reads the cell Parquets of `--arms` in `--tiers` under --predictions_dir (cells of other arms are not
loaded, and do not enter the control-level sample), computes the MASE denominators from the community
hourly series over a window that ends before the first origin, pools the errors per lead day,
averages over seeds and reports three descriptive tables: what forecast weather costs against
analysis weather, every arm against the control, and how the error grows with forecast age.

Each estimate is a geometric-mean ratio over communities with a percentile interval from a bootstrap that
resamples weather blocks, reported next to the number and share of communities whose own value points the same way.

Every table stands on the per-target intersection sample - the origins that every arm of the
family scored - so `--roster_window` and `--arms` are required rather than inferred.

Outputs under --output_dir: `denominators.csv`, `scores.parquet` (per seed, control-level common
sample), `scores_seed_mean.parquet`, `community_geomean.csv`, `weather_cost.csv`, `roster.csv` (forecast tier,
lead hours 24-71), `lead_day_profile.csv` (control arm), `failed_cells.csv`, `common_sample_log.csv`,
`run_environment.json` and `summary.md`.
"""

import argparse
import logging
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import inference, scoring
from rec_forecasting_benchmark.benchmark.run.persistence import write_run_environment
# the other scoring entry points read these names through this module
from rec_forecasting_benchmark.benchmark.scoring.scoring_io import (  # noqa: F401
    DENOMINATOR_WINDOW,
    SEASONAL_PERIOD_HOURS,
    TARGETS,
    BLOCK_COLUMN,
    STRATUM_COLUMN,
    DENOMINATOR_COLUMNS,
    QUARANTINE_DIR,
    CELL_INDEX_FILE,
    RUN_STATUS,
    ALIAS_STATUS,
    resolve_predictions_dir,
    read_indexed_predictions,
    read_predictions,
    load_block_ids,
    load_denominators,
    reportable_subset,
    denominator_window_relation,
    markdown_table,
)
from rec_forecasting_benchmark.utils.cli_lists import split_list

LOGGER = logging.getLogger("score_benchmark")


def main(argv: list[str] | None = None) -> int:
    """Scores the cells of --arms and writes the tables and summary.md; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions_dir", default="outputs/predictions",
                        help="predictions root with one grid-hash directory, or that grid-hash directory")
    parser.add_argument("--admitted_csv", default="outputs/admitted_communities.csv",
                        help="admission table of build_admitted_communities.py")
    parser.add_argument("--output_dir", default="outputs/scores", help="directory of the score tables and summary.md")
    parser.add_argument("--denominators_csv", default=None,
                        help="frozen denominator table; computed from the community series when omitted")
    parser.add_argument("--control_arm", default="seasonal_naive_168",
                        help="arm every ratio is taken against (default: the weekly seasonal naive)")
    parser.add_argument("--roster_window", required=True, help="training-window label of the roster, e.g. 26w")
    parser.add_argument("--arms", nargs="+", required=True, help="the roster, control included")
    parser.add_argument("--tiers", nargs="+", default=[inference.ANALYSIS_TIER, inference.FORECAST_TIER],
                        help="the weather tiers every cell must cover")
    parser.add_argument("--normalisation", default=scoring.RAW_NORMALISATION,
                        help="normalisation level of the reported tables when the tables carry the column")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md; overrides BENCHMARK_DATA_ROOT")
    arguments = parser.parse_args(argv)
    if arguments.data_root:
        from rec_forecasting_benchmark.benchmark.run.data_loading import set_data_root
        set_data_root(arguments.data_root)
    arguments.arms = split_list(arguments.arms)
    arguments.tiers = split_list(arguments.tiers)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pd.set_option("display.width", 220)

    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    admitted = pd.read_csv(arguments.admitted_csv)
    block_ids = load_block_ids(admitted)
    arms = list(arguments.arms)
    if arguments.control_arm not in arms:
        raise ValueError(f"the control arm {arguments.control_arm!r} is not in --arms {arms}")

    frames = read_predictions(arguments.predictions_dir, arms=arms, tiers=arguments.tiers)
    failed_shares = scoring.failed_cell_shares(frames)
    failed_shares.to_csv(out_dir / "failed_cells.csv", index=False)
    origin_stats = scoring.origin_statistics(frames)
    if origin_stats.empty:
        LOGGER.error("no scorable rows: every truth is null or the tables are empty")
        return 1
    community_targets = [tuple(row)
                         for row in origin_stats[["community_id", "target"]].drop_duplicates().itertuples(index=False)]
    denominators = load_denominators(community_targets, arguments.denominators_csv)
    denominators.to_csv(out_dir / "denominators.csv", index=False)

    sample_log = []
    # an arm the 5 % rule removes from a target's family must not, through its own failures, take
    # origins away from the arms that stay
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

    # Every table below stands on the per-target intersection sample: the origins every arm of the
    # family scored. Built on the control sample instead, an arm that fails on the hard origins would be
    # rewarded for it.
    per_target, estimates = {}, {}
    for target in TARGETS:
        target_stats = origin_stats[(origin_stats.target == target) & (origin_stats.window == arguments.roster_window)]
        if scoring.NORMALISATION_COLUMN in target_stats.columns:
            target_stats = target_stats[target_stats[scoring.NORMALISATION_COLUMN] == arguments.normalisation]
        if target_stats.empty:
            continue
        excluded = excluded_by_target.get(target, [])
        family_arms = [arm for arm in arms if arm not in excluded]
        intersection_report = {}
        intersection, removed = scoring.common_sample(target_stats, family_arms, "intersection",
                                                      arguments.control_arm, tiers=arguments.tiers,
                                                      report=intersection_report)
        sample_log.append(dict(level="intersection", target=target, arms=" ".join(family_arms),
                               removed_keys=removed, **intersection_report, kept_keys=len(
                                   intersection[["community_id", "target", "window", "origin"]].drop_duplicates())))
        per_target[target] = reportable_subset(
            scoring.seed_mean(scoring.pool_scores(intersection, denominators)), admitted, denominators)

    family = pd.concat(per_target.values(), ignore_index=True) if per_target else pd.DataFrame()
    if family.empty:
        LOGGER.error("no arm family survived the common sample; nothing to estimate")
        return 1

    geomean = scoring.aggregate_across_communities(family)
    geomean.to_csv(out_dir / "community_geomean.csv", index=False)

    # three estimates, all descriptive, all with a cluster bootstrap interval
    # and the count of communities pointing the same way
    weather_cost = inference.weather_cost_table(family, block_ids, arms=arms, targets=tuple(per_target),
                                                control_arm=arguments.control_arm)
    weather_cost.to_csv(out_dir / "weather_cost.csv", index=False)
    roster = inference.roster_table(family, block_ids, control_arm=arguments.control_arm,
                                    targets=tuple(per_target), level=inference.LEVEL_24_72H,
                                    tier=inference.FORECAST_TIER)
    roster.to_csv(out_dir / "roster.csv", index=False)
    profile = pd.concat([inference.lead_day_profile(family, block_ids, arguments.control_arm, tier,
                                                    targets=tuple(per_target))
                         for tier in arguments.tiers], ignore_index=True)
    profile.to_csv(out_dir / "lead_day_profile.csv", index=False)
    estimates = dict(weather_cost=weather_cost, roster=roster, lead_day_profile=profile)

    pd.DataFrame(sample_log).to_csv(out_dir / "common_sample_log.csv", index=False)
    write_run_environment(out_dir.parent, out_dir.name, extra=dict(
        entrypoint="score_benchmark", argv=" ".join(argv if argv is not None else sys.argv[1:]),
        denominator_window=list(DENOMINATOR_WINDOW), seasonal_period_hours=SEASONAL_PERIOD_HOURS,
        control_arm=arguments.control_arm, roster_window=arguments.roster_window,
        normalisation=arguments.normalisation, arms=arms, tiers=arguments.tiers))

    sections = [
        "# Benchmark scores\n",
        f"predictions: `{arguments.predictions_dir}`, control `{arguments.control_arm}`, roster window "
        f"`{arguments.roster_window}`, normalisation `{arguments.normalisation}`, tiers {arguments.tiers}, "
        f"arms {arms}\n",
        f"MASE denominator: in-sample mean |Y_t - Y_t-{SEASONAL_PERIOD_HOURS}| over "
        f"{DENOMINATOR_WINDOW[0]}..{DENOMINATOR_WINDOW[1]}, one constant per (community, target), "
        f"{denominator_window_relation(control_sample.origin)}\n",
        f"aliased forecast-tier cells (weather-free arms, no tier contrast): "
        f"{sorted(set(origin_stats.loc[origin_stats[scoring.ALIAS_COLUMN], 'arm'])) if scoring.ALIAS_COLUMN in origin_stats.columns else 'none'}\n",
        "Estimates are descriptive: a geometric-mean ratio over communities, a percentile interval "
        "from a bootstrap that resamples weather blocks, and `share_same_sign`, the fraction of "
        "communities on the same side as the mean. No hypothesis is tested.\n",
        "## Denominators\n", markdown_table(denominators),
        "## Failed cells\n", markdown_table(failed_shares),
        "## Common sample\n", markdown_table(pd.DataFrame(sample_log)),
        "## Geometric mean MASE across communities\n",
        markdown_table(geomean[geomean.lead_day.isin([inference.LEVEL_72H, inference.LEVEL_24_72H])]),
        "## What forecast weather costs (aifs against analysis)\n", markdown_table(weather_cost),
        "## Roster: every arm against the control, forecast tier, lead hours 24-71\n", markdown_table(roster),
        "## Error against forecast age\n", markdown_table(profile),
    ]
    (out_dir / "summary.md").write_text("\n".join(sections))
    print("\n".join(sections))
    LOGGER.info("written %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
