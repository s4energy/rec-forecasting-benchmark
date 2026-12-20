"""Diagnostic figures from finished score tables, in a fixed row order.

Reads the tables of one `evaluate_benchmark.py` run (`--evaluation_dir`: roster, weather cost, lead-day
profile, `breakdown/per_community_roster.csv`), optionally the family estimates of an
`evaluate_families.py` run (`--families_dir/*/estimates.csv`), further roster tables (`--extra_roster`, e.g. a
Timestral run), the simulated coverage (`--coverage_csv`) and, with `--predictions_dir`, month heatmaps (pooled R^2,
MASE, skill) of one arm and tier read from the cells of `--communities` (`monthly_scores.py`,
`monthly_mase_skill.py`). Rows follow `--arm_order` (arms absent from a table are skipped, the control arm has no
ratio against itself and is not drawn); nothing is sorted by value. Community axes use `--community_code_map_csv`,
never a community id. One target per figure.

Outputs under --output_dir: `fig_{kind}_{target}_{tag}.pdf` and `.png`; with the heatmaps
`monthly_pooled_r2_{target}_{tag}.csv` and `monthly_{mase,skill}_{target}_{tag}.csv`; and `figures_provenance.json`.
"""

import argparse
import logging
import pathlib
import re
import sys

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

from rec_forecasting_benchmark.benchmark.figures import evaluation_figures
from rec_forecasting_benchmark.benchmark.scoring import evaluation_io, inference, monthly_mase_skill, monthly_scores
from rec_forecasting_benchmark.benchmark.run import provenance_writer
from scripts.evaluation import score_benchmark
from rec_forecasting_benchmark.utils.cli_lists import joined_list, split_list

LOGGER = logging.getLogger("make_evaluation_figures")

DESIGN_ARM_ORDER = ["seasonal_naive_168", "ridge", "sarimax", "xgboost", "lightgbm", "catboost", "lstm",
                    "patchtst", "tft", "chronos2", "tirex2"]
HEADLINE_LEAD_DAY = "24-72h"
RATIO_AXIS_LABEL = "MAE ratio (arm / control)"
WEATHER_COST_AXIS_LABEL = "MAE ratio (forecast weather / analysis weather)"
FAMILY_AXIS_LABEL = "MAE ratio"
FAMILY_METRIC = "mae"
DISTRIBUTION_AXIS_LABEL = "MAE ratio to control"
TARGETS = evaluation_figures.TARGETS
HEATMAP_METRIC_NAMES = ("r2", "mase", "skill")
ERROR_HEATMAP_METRICS = ("mase", "skill")
DEFAULT_REFERENCE_ARM = "seasonal_naive_168"


def parse_arguments(argv):
    """Parses and normalises the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluation_dir", required=True,
                        help="output directory of one evaluate_benchmark.py run, e.g. "
                             "<scores_dir>/<target>/common_origins")
    parser.add_argument("--output_dir", required=True, help="directory of the figures")
    parser.add_argument("--tag", default=None, help="file name suffix; default the name of --evaluation_dir")
    parser.add_argument("--families_dir", default=None, help="directory of <family>/estimates.csv")
    parser.add_argument("--coverage_csv", default=None,
                        help="coverage.csv of simulate_interval_coverage.py; enables the coverage figure")
    parser.add_argument("--extra_roster", nargs="*", default=[],
                        help="further roster.csv or strata_contrasts.csv tables; the reference arm is read from the "
                             "sibling summary.md (control), the strata_contrasts `reference` column, or `vs_<arm>`")
    parser.add_argument("--strata_kinds", nargs="+", default=["all_hours", "sky_class"],
                        help="stratum_kind rows drawn from a strata_contrasts.csv (local_hour is not drawn)")
    parser.add_argument("--month_key", default=monthly_scores.YEAR_MONTH, choices=monthly_scores.MONTH_KEYS,
                        help="year_month keeps the years apart, calendar_month pools them")
    parser.add_argument("--arm_order", nargs="+", default=DESIGN_ARM_ORDER, help="arms drawn, in this order")
    parser.add_argument("--control_arm", default="seasonal_naive_168",
                        help="arm every ratio is taken against (default: the weekly seasonal naive)")
    parser.add_argument("--roster_tier", default=inference.FORECAST_TIER,
                        help="weather tier of the roster forest figure")
    parser.add_argument("--tiers", nargs="+", default=[inference.ANALYSIS_TIER, inference.FORECAST_TIER],
                        help="series of the lead-day figure")
    parser.add_argument("--lead_day_profile_arms", nargs="+", default=None,
                        help="arms of lead_day_profile.csv drawn as lead-day profile figures, one figure each "
                             "(default: the control arm only)")
    parser.add_argument("--lead_window", default=HEADLINE_LEAD_DAY,
                        help="lead window of the ratios (24-72h: lead hours 24-71)")
    parser.add_argument("--generation_strata_csv", default=None,
                        help="generation stratum per community; colours the per-community figures")
    parser.add_argument("--community_code_map_csv", default=None,
                        help="community_id to community_code map; labels the per-community figures")
    parser.add_argument("--predictions_dir", default=None, help="enables the month heatmap")
    parser.add_argument("--communities", nargs="+", default=None,
                        help="community ids, space or comma separated; heatmap rows and cells")
    parser.add_argument("--heatmap_arm", default="xgboost", help="arm of the month heatmap")
    parser.add_argument("--heatmap_tier", default=inference.FORECAST_TIER, help="weather tier of the month heatmap")
    parser.add_argument("--roster_window", default=None, help="window of the heatmap cells, e.g. 26w")
    parser.add_argument("--normalisation", default="raw", help="normalisation of the heatmap cells")
    parser.add_argument("--heatmap_metrics", nargs="+", default=list(HEATMAP_METRIC_NAMES),
                        help="month heatmaps drawn: r2, mase, skill (comma or space separated)")
    parser.add_argument("--denominators_csv", default=None,
                        help="denominators.csv (community_id,target,denominator,...,passes_floor); required for mase")
    parser.add_argument("--heatmap_reference_arm", default=DEFAULT_REFERENCE_ARM,
                        help="arm of the skill and of the common sample of mase")
    parser.add_argument("--heatmap_common_start", default=None,
                        help="first origin, inclusive, as a UTC timestamp with time zone (e.g. "
                             "2025-06-03T22:00:00+00:00 for the "
                             "common start 2025-06-04 of --common_start) of the skill and mase heatmaps; earlier "
                             "origins are dropped before the monthly pooling")
    arguments = parser.parse_args(argv)
    arguments.communities = joined_list(arguments.communities)
    arguments.extra_roster = split_list(arguments.extra_roster)
    arguments.strata_kinds = split_list(arguments.strata_kinds)
    arguments.arm_order = split_list(arguments.arm_order)
    arguments.tiers = split_list(arguments.tiers)
    arguments.heatmap_metrics = split_list(arguments.heatmap_metrics)
    arguments.lead_day_profile_arms = (split_list(arguments.lead_day_profile_arms)
                                       if arguments.lead_day_profile_arms is not None else [arguments.control_arm])
    unknown_metrics = sorted(set(arguments.heatmap_metrics) - set(HEATMAP_METRIC_NAMES))
    if unknown_metrics:
        parser.error(f"--heatmap_metrics {unknown_metrics} not in {list(HEATMAP_METRIC_NAMES)}")
    if arguments.predictions_dir is not None and not (arguments.communities and arguments.community_code_map_csv
                                                      and arguments.roster_window):
        parser.error("--predictions_dir needs --communities, --community_code_map_csv and --roster_window")
    if (arguments.predictions_dir is not None and "mase" in arguments.heatmap_metrics
            and arguments.denominators_csv is None):
        parser.error("--heatmap_metrics mase needs --denominators_csv")
    return arguments


def restrict_rows(table: pd.DataFrame, **equals) -> pd.DataFrame:
    """Rows whose columns equal the given values (compared as text); a column the table lacks is not filtered on."""
    for column, value in equals.items():
        if column in table.columns:
            table = table[table[column].astype(str) == str(value)]
    return table


def drawable_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Rows with a finite ratio and interval that are not flagged `not_applicable`."""
    keep = table[["ratio", "ci_low", "ci_high"]].notna().all(axis=1)
    if "not_applicable" in table.columns:
        keep &= ~table.not_applicable.fillna(False).astype(bool)
    return table[keep]


def present_in_order(order: list[str], labels, excluded=()) -> list[str]:
    """The labels of `order` that occur in `labels`, in that order, minus `excluded`."""
    available = set(labels)
    return [label for label in order if label in available and label not in excluded]


def label_rows(table: pd.DataFrame) -> pd.DataFrame:
    """`row_label` = `contrast` (families, Timestral) or `arm`; a clash is split by the compared cells"""
    base = table["contrast"] if "contrast" in table.columns else table["arm"]
    labels = base.astype(str)
    if labels.duplicated().any() and {"a", "b"} <= set(table.columns):
        labels = labels + " [" + table.a.astype(str) + " vs " + table.b.astype(str) + "]"
    return table.assign(row_label=labels)


def reference_arm(path: pathlib.Path, table: pd.DataFrame) -> str:
    """The reference arm of an extra roster table: its single `reference` value, else the control named in the
    `summary.md` next to it, else the `vs_<arm>` name of its directory; raises when none applies."""
    if "reference" in table.columns and table.reference.nunique() == 1:
        return str(table.reference.iloc[0])
    summary = path.parent / "summary.md"
    if summary.is_file():
        found = re.search(r"control `([^`]+)`", summary.read_text())
        if found:
            return found.group(1)
    if path.parent.name.startswith("vs_"):
        return path.parent.name[len("vs_"):]
    raise ValueError(f"cannot tell the reference arm of {path}")


def strata_contrast_rows(table: pd.DataFrame, kinds: list[str]) -> pd.DataFrame:
    """Error-strata rows of the given stratum kinds, labelled `<arm> [<kind>=<stratum>]` in `contrast`."""
    table = table[table.stratum_kind.isin(kinds)]
    names = table.arm.astype(str) + " [" + table.stratum_kind.astype(str) + "=" + table.stratum.astype(str) + "]"
    return table.assign(contrast=names)


def save(fig, out_dir: pathlib.Path, kind: str, target: str, tag: str, written: list[dict]) -> None:
    """Saves `fig_<kind>_<target>_<tag>` as PDF and PNG, closes the figure and records the files in `written`."""
    stem = out_dir / f"fig_{kind}_{target}_{tag}"
    paths = evaluation_figures.save_figure(fig, stem)
    plt.close(fig)
    written.append(dict(kind=kind, target=target, tag=tag, files=[path.name for path in paths]))
    LOGGER.info("wrote %s", stem)


def forest_figures(table: pd.DataFrame, kind: str, tag: str, arm_order: list[str], control_arm: str | None,
                   x_label: str, out_dir: pathlib.Path, written: list[dict]) -> None:
    """One forest figure per target: drawable rows in --arm_order, then labels outside it; the control arm
    is not drawn."""
    table = drawable_rows(label_rows(table))
    for target in TARGETS:
        rows = table[table.target == target]
        if rows.empty:
            continue
        labels = rows.row_label.tolist()
        known_arms = set(arm_order)
        order = (present_in_order(arm_order, labels, excluded=[control_arm])
                 + [label for label in labels if label not in known_arms and label != control_arm])
        if not order:
            continue
        save(evaluation_figures.plot_ratio_forest(rows, order, "row_label", x_label), out_dir, kind, target, tag,
             written)


def read_monthly_heatmap_table(arguments, target: str) -> pd.DataFrame:
    """Pooled R2 per community and month of the heatmap arm, tier, window and normalisation on --communities."""
    grid_dir = score_benchmark.resolve_predictions_dir(arguments.predictions_dir)
    index = pd.read_csv(grid_dir / score_benchmark.CELL_INDEX_FILE)
    communities = evaluation_io.parse_communities(arguments.communities)
    selected = evaluation_io.filter_index(index, communities, [arguments.heatmap_arm], [arguments.heatmap_tier],
                                          [arguments.roster_window], [arguments.normalisation], targets=[target])
    statistics = monthly_scores.read_indexed_origin_month_statistics(grid_dir, selected, arguments.month_key)
    return monthly_scores.pooled_r2_from_statistics(statistics)


def lead_day_title(arm: str, control_arm: str) -> str:
    """Title of a lead-day profile panel; the control arm is marked as such."""
    return f"{arm} (control)" if arm == control_arm else arm


def restrict_to_common_start(statistics: pd.DataFrame, common_start) -> pd.DataFrame:
    """Rows of `statistics` whose origin is at or after `common_start` (all rows when it is None)"""
    if common_start is None:
        return statistics
    first_origin = pd.Timestamp(common_start)
    if first_origin.tzinfo is None:
        raise ValueError(f"--heatmap_common_start {common_start!r} needs a time zone, e.g. +00:00")
    return statistics[pd.to_datetime(statistics.origin, utc=True) >= first_origin]


def read_error_statistics(arguments, target: str) -> pd.DataFrame:
    """Error statistics of the heatmap arm and the reference arm, both on the heatmap tier and window

    The reference arm's `aifs` cells are `alias` rows of its `analysis` run cells (the weekly naive reads no
    weather); `filter_index` adds the source runs, whose own tier is dropped here.
    """
    grid_dir = score_benchmark.resolve_predictions_dir(arguments.predictions_dir)
    index = pd.read_csv(grid_dir / score_benchmark.CELL_INDEX_FILE)
    communities = evaluation_io.parse_communities(arguments.communities)
    arms = list(dict.fromkeys([arguments.heatmap_arm, arguments.heatmap_reference_arm]))
    selected = evaluation_io.filter_index(index, communities, arms, [arguments.heatmap_tier],
                                          [arguments.roster_window], [arguments.normalisation], targets=[target])
    statistics = monthly_mase_skill.read_indexed_error_statistics(grid_dir, selected, arguments.month_key)
    statistics = restrict_to_common_start(statistics[statistics.tier == arguments.heatmap_tier],
                                          arguments.heatmap_common_start)
    if arguments.heatmap_reference_arm not in set(statistics.arm):
        raise ValueError(f"no cell of the reference arm {arguments.heatmap_reference_arm!r} on tier "
                         f"{arguments.heatmap_tier!r}, window {arguments.roster_window!r}, target {target!r}")
    return statistics


def main(argv: list[str] | None = None) -> int:
    """Draws every figure the inputs allow and writes `figures_provenance.json`; returns the exit code."""
    arguments = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    scores_dir = pathlib.Path(arguments.evaluation_dir)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = arguments.tag or scores_dir.name
    written, inputs = [], [str(scores_dir)]
    codes = pd.read_csv(arguments.community_code_map_csv) if arguments.community_code_map_csv else None
    strata = pd.read_csv(arguments.generation_strata_csv) if arguments.generation_strata_csv else None

    roster_all_tiers = pd.read_csv(scores_dir / "roster.csv")
    roster = restrict_rows(roster_all_tiers, tier=arguments.roster_tier, lead_day=arguments.lead_window)
    forest_figures(roster, "roster", tag, arguments.arm_order, arguments.control_arm, RATIO_AXIS_LABEL,
                   out_dir, written)

    weather_cost = restrict_rows(pd.read_csv(scores_dir / "weather_cost.csv"), lead_day=arguments.lead_window)
    forest_figures(weather_cost, "weathercost", tag, arguments.arm_order, None,
                   WEATHER_COST_AXIS_LABEL, out_dir, written)

    for extra in arguments.extra_roster:
        extra_path = pathlib.Path(extra)
        inputs.append(str(extra_path))
        table = pd.read_csv(extra_path)
        reference = reference_arm(extra_path, table)
        if "stratum_kind" in table.columns:
            table = strata_contrast_rows(table, arguments.strata_kinds)
        table = restrict_rows(table, tier=arguments.roster_tier, lead_day=arguments.lead_window)
        forest_figures(table, "roster", f"{tag}_{extra_path.parent.name}", arguments.arm_order, reference,
                       f"MAE ratio (arm / {reference})", out_dir, written)

    profile = pd.read_csv(scores_dir / "lead_day_profile.csv")
    for target in TARGETS:
        for arm in arguments.lead_day_profile_arms:
            rows = drawable_rows(profile[(profile.target == target) & (profile.arm == arm)])
            if rows.empty:
                LOGGER.warning("lead-day profile of %s, %s: no drawable rows", arm, target)
                continue
            save(evaluation_figures.plot_lead_day_profile(
                     rows, [tier for tier in arguments.tiers if tier in set(rows.tier)],
                     title=lead_day_title(arm, arguments.control_arm)),
                 out_dir, f"leaddayprofile_{arm}", target, tag, written)

    per_community = pd.read_csv(scores_dir / "breakdown" / "per_community_roster.csv")
    per_community = restrict_rows(per_community, tier=arguments.roster_tier, lead_day=arguments.lead_window)
    for target in TARGETS:
        rows = per_community[(per_community.target == target) & (per_community.arm != arguments.control_arm)]
        arms = present_in_order(arguments.arm_order, rows.arm.unique())
        if rows.empty or not arms:
            continue
        target_strata = strata if target == "generation" else None
        save(evaluation_figures.plot_community_distribution(rows, arms, strata=target_strata, community_codes=codes,
                                                             y_label=DISTRIBUTION_AXIS_LABEL),
             out_dir, "communitydistribution", target, tag, written)

    if arguments.families_dir is not None:
        inputs.append(str(arguments.families_dir))
        for estimates_path in sorted(pathlib.Path(arguments.families_dir).glob("*/estimates.csv")):
            estimates = restrict_rows(pd.read_csv(estimates_path), metric=FAMILY_METRIC, lead_day=arguments.lead_window)
            forest_figures(estimates, "family", estimates_path.parent.name, arguments.arm_order,
                           arguments.control_arm, FAMILY_AXIS_LABEL, out_dir, written)

    if arguments.coverage_csv is not None:
        inputs.append(str(arguments.coverage_csv))
        coverage = pd.read_csv(arguments.coverage_csv)
        coverage = coverage[coverage.phi_setting.astype(str) == evaluation_figures.ESTIMATED_PHI]
        targets_of = coverage.contrast.map(evaluation_figures.contrast_target)
        for target in TARGETS:
            rows = coverage[targets_of == target]
            if not rows.empty:
                save(evaluation_figures.plot_coverage(rows), out_dir, "coverage", target, tag, written)

    heatmap_settings = None
    if arguments.predictions_dir is not None:
        communities = evaluation_io.parse_communities(arguments.communities)
        shown_codes = codes[codes.community_id.isin(communities)]
        heatmap_settings = dict(arm=arguments.heatmap_arm, tier=arguments.heatmap_tier, communities=communities,
                                roster_window=arguments.roster_window, normalisation=arguments.normalisation,
                                month_key=arguments.month_key,
                                predictions_dir=str(arguments.predictions_dir))
        heatmap_settings.update(metrics=arguments.heatmap_metrics)
        error_metrics = [metric for metric in ERROR_HEATMAP_METRICS if metric in arguments.heatmap_metrics]
        denominators = None
        if error_metrics:
            heatmap_settings.update(
                lead_hours="24-71",
                lead_day_aggregation="absolute errors pooled within lead day 2 (24-47) and 3 (48-71), then the "
                                     "mean of the two lead-day MAEs; MAE averaged over seeds",
                denominators_csv=arguments.denominators_csv, reference_arm=arguments.heatmap_reference_arm,
                common_sample="origins all cells of arm and reference produced and none failed at",
                common_start=arguments.heatmap_common_start,
                mase_colour_clip=[0, evaluation_figures.MASE_COLOUR_MAX], skill_colour_clip_percent=[-50, 50],
                mase_floor="mase is NaN where passes_floor is False; skill is still computed")
            if "mase" in error_metrics:
                inputs.append(str(arguments.denominators_csv))
            if arguments.denominators_csv:
                denominators = monthly_mase_skill.read_denominators(arguments.denominators_csv)
        for target in TARGETS:
            if "r2" in arguments.heatmap_metrics:
                monthly = read_monthly_heatmap_table(arguments, target)
                if not monthly.empty:
                    monthly.to_csv(out_dir / f"monthly_pooled_r2_{target}_{tag}.csv", index=False)
                    save(evaluation_figures.plot_month_heatmap(monthly, target, shown_codes), out_dir,
                         f"monthheatmap_{arguments.heatmap_arm}_{arguments.heatmap_tier}", target, tag, written)
            if not error_metrics:
                continue
            statistics = read_error_statistics(arguments, target)
            table = monthly_mase_skill.mase_skill_from_statistics(statistics, denominators,
                                                                  arguments.heatmap_reference_arm)
            table = table[table.arm == arguments.heatmap_arm]
            if table.empty:
                continue
            for metric in error_metrics:
                table.to_csv(out_dir / f"monthly_{metric}_{target}_{tag}.csv", index=False)
                save(evaluation_figures.plot_month_heatmap(table, target, shown_codes, metric=metric), out_dir,
                     f"monthheatmap_{metric}_{arguments.heatmap_arm}_{arguments.heatmap_tier}", target, tag, written)

    provenance_writer.write_sidecar(
        out_dir / "figures_provenance.json", argv=list(argv if argv is not None else sys.argv[1:]),
        inputs=inputs, tag=tag, arm_order=arguments.arm_order, control_arm=arguments.control_arm,
        roster_tier=arguments.roster_tier, lead_day_arms=arguments.lead_day_profile_arms,
        lead_day=arguments.lead_window,
        tiers=arguments.tiers, coverage_csv=arguments.coverage_csv, strata_csv=arguments.generation_strata_csv,
        community_codes=arguments.community_code_map_csv, heatmap=heatmap_settings, figures=written)
    return 0


if __name__ == "__main__":
    sys.exit(main())
