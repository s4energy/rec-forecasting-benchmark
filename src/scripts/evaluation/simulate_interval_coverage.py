"""Coverage of the interval methods of `intervals.py` under variance components estimated from the main evaluation.

Pointwise mode (default). Calibration contrasts, read from the cells of the main grid only (roster window and
normalisation given, arms xgboost, chronos2 and xgboost_level, tiers analysis and aifs; no other cell is read):
- T1: xgboost aifs against analysis, for consumption and generation;
- T2: chronos2 against xgboost on aifs, for consumption;
- T3: the tuning-like arm-vs-arm contrast xgboost_level against xgboost on aifs, for each target;
all at lead hours 24-71. T1 and T2 share one common sample (arms xgboost and chronos2), T3 has its own (arms
xgboost and xgboost_level), so adding T3 leaves T1 and T2 unchanged. The sample is built as `evaluate_benchmark.py`
builds it. With `--communities all` and the default common start, the T1 and T2 point estimates are checked against
the evaluation tables to 1e-9 (no table has an xgboost_level row, so T3 is not checked). The defaults are the
per-target evaluation tables (`--denominators_csv` and `--reference_evaluation_dir` with a `{target}` placeholder;
level floor only, every community reportable for both targets); their roster is read against seasonal_naive_168, so
T2 is checked as the chronos2 row minus the xgboost row at the aifs tier.
For each contrast the components of `coverage_simulation` are estimated from the (community, week) log ratios; the
simulation then runs for each `--phi` setting (`estimated` or a number) and reports the coverage of
block_percentile, t, bca, two_way, two_way_mbb4 and two_way_mbb8 against `true_value`.
Outputs under --output_dir: components.csv, coverage.csv, evaluation_provenance.json, summary.md.

--communities all | a community set of --families (`late16`, `early7`, `all_scored`; a set given per target is read
per target) | community ids.

--family_band mode: simulated simultaneous coverage of the sup-t band of each --family on each --community_set, with
the joint iid draw over the union of weather blocks and ISO weeks and the band code of `family_evaluation`. The
readings and their targets are the family's `outcomes`; each reading is simulated from the components of
`<--calibration_contrast>_<target>` estimated on the set's communities of that target. Two schemes, both
conventions:
- exchangeable (`EFFECT_CORRELATION_CONVENTION`): readings of one target share the block, community, AR(1) week and
  baseline week random effects with effect correlation rho (--rho grid, in [0, 1]; rho correlates the effects, not
  the readings, whose measured correlation is reported as reading_correlation_*), residuals independent, readings
  of different targets independent;
- ladder identity (`LADDER_IDENTITY_CONVENTION`): a target whose three readings are X/Y, Y/Z, X/Z
  (`ladder_identities`, read from the contrasts) simulates X/Y and Y/Z with effect correlation over --rho_base
  (in [-1, 1]; give negative values as `--rho_base=-0.5,...`) and forms X/Z as their sum (exact identity).
The admission value of a (family, set) is the smallest coverage over the family's grid at the estimated phi; the
coverage rule of --tuning_rule decides `holds`. Outputs under --output_dir: band_coverage.csv,
band_coverage_args.txt (one `--band_coverage FAMILY@SET=COV,MCSE,N_REPS,M,FAMILIES_SHA12,RULE_SHA12` line per row
for evaluate_families.py), band_coverage_full.csv (every phi and rho setting), band_coverage_readings.csv (per
reading: band, pointwise two_way and studentised coverage), components.csv, probe.csv (wall time and peak RSS per
family and set), provenance.json, summary.md.
"""

import argparse
import concurrent.futures
import hashlib
import json
import logging
import pathlib
import re
import resource
import sys
import time

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import (coverage_simulation, evaluation_io, family_evaluation,
                                                         inference, intervals, scoring)
from rec_forecasting_benchmark.benchmark.run import provenance_writer
from scripts.evaluation import score_benchmark
from rec_forecasting_benchmark.utils.cli_lists import joined_list, split_list

LOGGER = logging.getLogger("simulate_interval_coverage")

CONTROL = inference.COVERAGE_SIMULATION_REFERENCE_ARM
COMPARED_ARM = "chronos2"
LEVEL_ARM = "xgboost_level"
TARGETS = ("consumption", "generation")
REFERENCE_TOLERANCE = 1e-9
ESTIMATED = "estimated"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_REFERENCE_EVALUATION_DIR = "outputs/scores/{target}/common_origins"
TARGET_PLACEHOLDER = "{target}"
DEFAULT_FAMILIES = "config/journal_benchmark/families/tuning_families.yaml"
DEFAULT_RULE = "config/journal_benchmark/tuning/tuning_rule.yaml"
DEFAULT_CALIBRATION_CONTRAST = "T3_tuning_like"
CALIBRATION_GROUPS = {
    "default_roster": dict(consumption=[CONTROL, COMPARED_ARM], generation=[CONTROL]),
    "tuning_like": dict(consumption=[CONTROL, LEVEL_ARM], generation=[CONTROL, LEVEL_ARM]),
}
CONTRASTS = {
    "T1_consumption": dict(target="consumption", table="weather_cost", arm=CONTROL, group="default_roster",
                           reference_row=True),
    "T1_generation": dict(target="generation", table="weather_cost", arm=CONTROL, group="default_roster",
                          reference_row=True),
    "T2_consumption_chronos2_vs_xgboost": dict(target="consumption", table="roster", arm=COMPARED_ARM,
                                               group="default_roster", reference_row=True),
    "T3_tuning_like_consumption": dict(target="consumption", table="roster", arm=LEVEL_ARM, group="tuning_like",
                                       reference_row=False),
    "T3_tuning_like_generation": dict(target="generation", table="roster", arm=LEVEL_ARM, group="tuning_like",
                                      reference_row=False),
}
SIMULATED_LEVEL = inference.LEVEL_24_72H
SIMULATED_METRICS = ("mae", "mase")
EFFECT_CORRELATION_CONVENTION = (
    "Convention: rho is the correlation of the random effects, not of the readings. Readings of "
    "the same target share the weather-block, community, AR(1) week and baseline week random effects with "
    "correlation rho (sqrt(rho) * shared + sqrt(1 - rho) * own, marginal law unchanged), residuals independent; "
    "readings of different targets are independent. The measured correlation of the simulated estimates of two "
    "readings of one target is reported per setting (reading_correlation_mean/min/max). Admission value = minimum "
    "coverage over the rho grid at the estimated phi.")
LADDER_IDENTITY_CONVENTION = (
    "Convention: a target whose three readings form the contrasts "
    "X/Y, Y/Z and X/Z of three selectors (detected from the families file, `ladder_identities`) is simulated so that "
    "log(X/Z) = log(X/Y) + log(Y/Z) holds exactly per community and replication: the two base readings X/Y and Y/Z "
    "each have the marginal law of the target's calibration components; their weather-block, community, baseline "
    "week and AR(1) week effects are standardised draws z1 and rho_base * z1 + sqrt(1 - rho_base^2) * z2 (valid for "
    "rho_base in [-1, 1], marginal laws unchanged), residuals independent; the third reading's estimate, draws and "
    "truth are the sums of the base readings'. Admission value = minimum coverage over the rho_base grid at the "
    "estimated phi.")


def parse_arguments(argv):
    """Parses and checks the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions_dir", default="outputs/predictions",
                        help="predictions root with one grid-hash directory, or that grid-hash directory")
    parser.add_argument("--admitted_csv", default="outputs/admitted_communities.csv",
                        help="admission table of build_admitted_communities.py")
    parser.add_argument("--denominators_csv", default=f"{DEFAULT_REFERENCE_EVALUATION_DIR}/denominators.csv",
                        help="denominator table; {target} is replaced by each target and the per-target tables "
                             "are joined (default: the per-target tables of the main evaluation, level floor only)")
    parser.add_argument("--reference_evaluation_dir", default=DEFAULT_REFERENCE_EVALUATION_DIR,
                        help="output directory of an evaluate_benchmark.py run whose weather_cost.csv and "
                             "roster.csv the point estimates are checked against; {target} is replaced by the "
                             "contrast's target")
    parser.add_argument("--communities", nargs="+", default="all",
                        help="all | a community set of --families | community ids, space or comma separated")
    parser.add_argument("--contrasts", nargs="+", default=",".join(CONTRASTS),
                        help="calibration contrasts of the pointwise mode, space or comma separated")
    parser.add_argument("--common_start", default="2025-06-04", help="first origin, inclusive: none | YYYY-MM-DD "
                                                                     "(origin day, 00:00 Europe/Vienna)")
    parser.add_argument("--roster_window", default=inference.ROSTER_WINDOW,
                        help="training window of the calibration cells")
    parser.add_argument("--normalisation", default=scoring.RAW_NORMALISATION,
                        help="normalisation of the calibration cells")
    parser.add_argument("--phi", nargs="+", default="estimated,0,0.6,0.9",
                        help="space or comma separated week autocorrelations simulated: `estimated` or numbers")
    parser.add_argument("--interval_methods", nargs="+", default=list(coverage_simulation.DEFAULT_METHODS),
                        help="interval methods simulated (the names of evaluate_benchmark.py --interval_methods)")
    parser.add_argument("--n_reps", type=int, default=1000, help="simulated replications per setting")
    parser.add_argument("--n_resamples", type=int, default=2000,
                        help="pointwise mode; the family band takes the family's n_resamples")
    parser.add_argument("--seed", type=int, default=20261011, help="seed of the simulation")
    parser.add_argument("--n_workers", type=int, default=1,
                        help="processes over (contrast, phi) or (family, set, phi, rho) settings")
    parser.add_argument("--families", default=DEFAULT_FAMILIES, help="families file: community sets, family outcomes")
    parser.add_argument("--family_band", action="store_true",
                        help="simulate the simultaneous coverage of the family sup-t band")
    parser.add_argument("--family", action="append", default=[], help="family of --families; repeatable")
    parser.add_argument("--community_set", action="append", default=[], help="community set of --families; repeatable")
    parser.add_argument("--calibration_contrast", default=DEFAULT_CALIBRATION_CONTRAST,
                        help="prefix of the per-target calibration contrast, <prefix>_<target> in CONTRASTS")
    parser.add_argument("--rho", nargs="+", default="0,0.5,0.9", help="random-effect correlation grid of readings of "
                                                                      "one target (exchangeable scheme); not the "
                             "correlation of the readings, which is measured and reported")
    parser.add_argument("--rho_base", nargs="+", default="-0.5,0,0.5,0.9",
                        help="effect correlation grid of the two base readings of a ladder target (identity scheme), "
                             "in [-1, 1]")
    parser.add_argument("--tuning_rule", default=DEFAULT_RULE, help="rule file with the coverage_rule block")
    parser.add_argument("--output_dir", required=True, help="directory of the coverage outputs")
    arguments = parser.parse_args(argv)
    arguments.communities = joined_list(arguments.communities)
    arguments.contrasts = joined_list(arguments.contrasts)
    arguments.phi = joined_list(arguments.phi)
    arguments.rho = joined_list(arguments.rho)
    arguments.rho_base = joined_list(arguments.rho_base)
    arguments.interval_methods = split_list(arguments.interval_methods)
    arguments.phi = [token.strip() for token in arguments.phi.split(",") if token.strip()]
    arguments.contrasts = [token.strip() for token in arguments.contrasts.split(",") if token.strip()]
    arguments.rho = [float(token) for token in arguments.rho.split(",") if token.strip()]
    arguments.rho_base = [float(token) for token in arguments.rho_base.split(",") if token.strip()]
    unknown = sorted(set(arguments.contrasts) - set(CONTRASTS))
    if unknown:
        raise ValueError(f"unknown contrasts {unknown}; choose from {list(CONTRASTS)}")
    if arguments.family_band and not (arguments.family and arguments.community_set):
        raise ValueError("--family_band needs at least one --family and one --community_set")
    if any(not 0.0 <= rho <= 1.0 for rho in arguments.rho) or not arguments.rho:
        raise ValueError(f"--rho needs values in [0, 1], got {arguments.rho}")
    if any(not -1.0 <= rho <= 1.0 for rho in arguments.rho_base) or not arguments.rho_base:
        raise ValueError(f"--rho_base needs values in [-1, 1], got {arguments.rho_base}")
    return arguments


def resolve_path(value) -> pathlib.Path:
    """`value` as a path; a relative path is resolved against the repository root, not the working directory."""
    path = pathlib.Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def file_sha256(path) -> str:
    """Hex sha256 of the file's bytes."""
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def input_file_record(path, **extra) -> dict:
    """Path as given, its absolute path (relative paths are read from the working directory) and sha256"""
    resolved = pathlib.Path(path).resolve()
    return dict(path=str(path), absolute_path=str(resolved), sha256=file_sha256(resolved), **extra)


def input_tables_record(arguments) -> dict:
    """Provenance of the admitted-communities table and the cell index the calibration reads"""
    index_path = score_benchmark.resolve_predictions_dir(arguments.predictions_dir) / score_benchmark.CELL_INDEX_FILE
    return dict(admitted_csv=input_file_record(arguments.admitted_csv),
                cell_index=input_file_record(index_path, n_rows=len(pd.read_csv(index_path))),
                path_style="`path` as given on the command line or derived from --predictions_dir; `absolute_path` "
                           "resolved against the working directory the run was started in")


def read_calibration_statistics(arguments, communities_by_target: dict[str, list[int]],
                                arms_by_target: dict[str, list[str]]) -> tuple[pd.DataFrame, int]:
    """Origin statistics of the main-grid cells the calibration contrasts need, read one table at a time, and the
    number of index rows read"""
    grid_dir = score_benchmark.resolve_predictions_dir(arguments.predictions_dir)
    index = pd.read_csv(grid_dir / score_benchmark.CELL_INDEX_FILE)
    tiers = [inference.ANALYSIS_TIER, inference.FORECAST_TIER]
    rows = [evaluation_io.filter_index(index, communities_by_target[target], arms, tiers, [arguments.roster_window],
                                       [arguments.normalisation], targets=[target])
            for target, arms in arms_by_target.items()]
    rows = pd.concat(rows, ignore_index=True)
    LOGGER.info("reading %d index rows of %s", len(rows),
                {target: len(communities_by_target[target]) for target in arms_by_target})
    return evaluation_io.read_indexed_statistics(grid_dir, rows), len(rows)


def communities_with_cells(arguments, admitted: pd.DataFrame) -> list[int]:
    """Admitted communities that have cells in the grid directory"""
    grid_dir = score_benchmark.resolve_predictions_dir(arguments.predictions_dir)
    in_index = set(pd.read_csv(grid_dir / score_benchmark.CELL_INDEX_FILE).community_id.unique())
    return sorted(int(community) for community in set(admitted.community_id) & in_index)


def resolve_communities(arguments, setting: str, admitted: pd.DataFrame) -> dict[str, list[int]]:
    """Communities per target: `all` (admitted with cells, both targets alike), community ids, or a community set of
    --families (a set given per target is read per target; members not admitted for a target are left out)"""
    if setting == "all":
        communities = communities_with_cells(arguments, admitted)
        return {target: communities for target in TARGETS}
    if re.fullmatch(r"\d+(,\d+)*", setting):
        communities = evaluation_io.parse_communities(setting)
        return {target: communities for target in TARGETS}
    _, meta = family_evaluation.load_families(resolve_path(arguments.families))
    if setting not in meta["community_sets"]:
        raise ValueError(f"community set {setting!r} is not in {arguments.families}: "
                         f"{sorted(meta['community_sets'])}")
    return family_evaluation.parse_communities_setting(setting, TARGETS, admitted, meta["community_sets"])


def calibration_specs(arguments, communities_by_target: dict[str, list[int]], groups: list[str]):
    """(contrast specs and week sums by group, common start, number of index rows read).

    Each group of `CALIBRATION_GROUPS` has its own common sample over its arms, so the contrasts of one group do
    not depend on the arms of another."""
    arms_by_target = {target: sorted({arm for group in groups for arm in CALIBRATION_GROUPS[group].get(target, [])})
                      for target in TARGETS}
    arms_by_target = {target: arms for target, arms in arms_by_target.items() if arms}
    statistics, n_rows = read_calibration_statistics(arguments, communities_by_target, arms_by_target)
    common_start = evaluation_io.resolve_common_start(arguments.common_start, [], CONTROL)
    if common_start is not None:
        statistics = statistics[statistics.origin >= common_start]
    denominators = load_denominators(arguments.denominators_csv)
    admitted_all = pd.read_csv(arguments.admitted_csv)
    tiers = [inference.ANALYSIS_TIER, inference.FORECAST_TIER]
    by_group = {}
    for group in groups:
        group_arms = {arm for arms in CALIBRATION_GROUPS[group].values() for arm in arms}
        group_statistics = statistics[statistics.arm.isin(group_arms)]
        if group_statistics[scoring.FAILED_HOURS_COLUMN].sum() > 0:
            raise ValueError(f"the calibration cells of group {group} hold failed origins; the main evaluation of the "
                             f"models with default settings had none, so the calibration is not that evaluation")
        intersections, per_target = {}, {}
        for target, arms in CALIBRATION_GROUPS[group].items():
            target_stats = group_statistics[(group_statistics.target == target)
                                            & (group_statistics.window == arguments.roster_window)
                                            & (group_statistics[scoring.NORMALISATION_COLUMN] == arguments.normalisation)
                                            & group_statistics.arm.isin(arms)]
            intersection, _ = scoring.common_sample(target_stats, arms, "intersection", CONTROL, tiers=tiers)
            intersections[target] = intersection
            admitted = admitted_all[admitted_all.community_id.isin(communities_by_target[target])]
            per_target[target] = score_benchmark.reportable_subset(
                scoring.seed_mean(scoring.pool_scores(intersection, denominators)), admitted, denominators)
        family = pd.concat(per_target.values(), ignore_index=True)
        specs = intervals.contrast_specs(family, [CONTROL], tuple(per_target), CONTROL, tiers)
        week_sums = {target: intervals.WeekSums(intersections[target]) for target in intersections}
        by_group[group] = (specs, week_sums)
    return by_group, common_start, n_rows


def path_for_target(template: str, target: str) -> str:
    """Replaces the `{target}` placeholder of a path template."""
    return template.replace(TARGET_PLACEHOLDER, target)


def load_denominators(template: str) -> pd.DataFrame:
    """One denominator table, or with {target} the per-target tables joined; each must hold its target only"""
    if TARGET_PLACEHOLDER not in template:
        return score_benchmark.load_denominators([], template)
    tables = []
    for target in TARGETS:
        path = path_for_target(template, target)
        table = score_benchmark.load_denominators([], path)
        if set(table.target.unique()) != {target}:
            raise ValueError(f"{path} holds the targets {sorted(table.target.unique())}, expected [{target!r}]")
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def denominator_sources(template: str) -> dict:
    """Path and sha256 of each denominator table the run read (per target with {target})"""
    paths = ({target: path_for_target(template, target) for target in TARGETS} if TARGET_PLACEHOLDER in template
             else {"all_targets": template})
    return {key: {"path": path, "sha256": file_sha256(path)} for key, path in paths.items()}


def pick_spec(specs: dict, definition: dict):
    """The one contrast spec of a calibration contrast (target, arm, and lead hours 24-71 for weather_cost); raises
    unless exactly one matches."""
    key = dict(target=definition["target"], arm=definition["arm"])
    if definition["table"] == "weather_cost":
        key["lead_day"] = inference.LEVEL_24_72H
    matching = [spec for spec in specs[definition["table"]]
                if all(spec.key.get(column) == value for column, value in key.items())]
    if len(matching) != 1:
        raise ValueError(f"calibration contrast {key} matches {len(matching)} contrasts")
    return matching[0]


def check_against_reference(reference_dir: pathlib.Path, definition: dict, mean_log_ratio: float) -> float:
    """Absolute difference between the contrast's mean log ratio and the evaluation table's.

    A roster read against another control (the default tables use `control_arm` seasonal_naive_168, from the
    directory's evaluation_provenance.json) gives the contrast as the arm's row minus the control arm's row at the
    forecast tier: on one common sample the mean of the log ratio differences is the difference of the means."""
    table = pd.read_csv(reference_dir / f"{definition['table']}.csv")
    provenance = json.loads((reference_dir / "evaluation_provenance.json").read_text())
    roster_control = provenance.get("control_arm", CONTROL)

    def table_value(arm: str) -> float:
        rows = table[(table.target == definition["target"]) & (table.arm == arm)]
        if definition["table"] == "weather_cost":
            rows = rows[rows.lead_day.astype(str) == inference.LEVEL_24_72H]
        elif roster_control != CONTROL:
            rows = rows[(rows.tier == inference.FORECAST_TIER) & (rows.lead_day.astype(str) == inference.LEVEL_24_72H)]
        if len(rows) != 1:
            raise ValueError(f"the table {reference_dir / definition['table']}.csv has {len(rows)} rows for "
                             f"{definition}, arm {arm}")
        return float(rows.mean_log_ratio.iloc[0])

    value = table_value(definition["arm"])
    if definition["table"] == "roster" and roster_control != CONTROL:
        value -= table_value(CONTROL)
    return abs(value - mean_log_ratio)


def contrast_calibration(definition: dict, by_group: dict, block_ids) -> dict:
    """Spec, week log ratios, components and the simulation design of one calibration contrast"""
    specs, week_sums = by_group[definition["group"]]
    spec = pick_spec(specs, definition)
    sums = week_sums[spec.target]
    days = intervals.level_days(spec.level_a)
    log_ratios = coverage_simulation.week_log_ratios(sums, spec.d.index, spec.cell_a, spec.cell_b, days)
    components = coverage_simulation.estimate_components(log_ratios, block_ids)
    community_ids = np.unique(log_ratios.community_id.to_numpy())
    block_keys = pd.Series(block_ids).reindex(community_ids).to_numpy()
    week_positions = np.unique(log_ratios.week_position.to_numpy())
    week_labels = sums.weeks[np.searchsorted(sums.week_positions, week_positions)]
    design = coverage_simulation.TargetDesign(components, block_keys, week_labels, week_positions)
    return dict(spec=spec, log_ratios=log_ratios, components=components, design=design,
                community_ids=[int(community) for community in community_ids])


def component_row(name: str, calibration: dict) -> dict:
    """Row of components.csv for one calibration contrast: pairs, blocks, mean log ratio, true value, components."""
    block_index = np.unique(calibration["design"].block_keys, return_inverse=True)[1]
    return dict(contrast=name, n_pairs=len(calibration["log_ratios"]), n_blocks=int(block_index.max()) + 1,
                mean_log_ratio_d=float(calibration["spec"].d.mean()),
                true_value=coverage_simulation.true_value(calibration["components"]),
                **vars(calibration["components"]))


def run_setting(task: tuple) -> tuple[str, str, float, pd.DataFrame]:
    """Coverage run of one (contrast, phi) setting; a top-level function so a process pool can run it."""
    name, phi_label, components, block_index, week_positions, methods, n_reps, n_resamples, seed = task
    result = coverage_simulation.coverage_run(components, block_index, week_positions, methods, n_reps,
                                              n_resamples, seed)
    return name, phi_label, components.phi, result


def family_reading_targets(family) -> list[str]:
    """Targets of the family's outcome readings, in their order; each must be a 24-72h MAE/MASE reading, the
    only level and metric the simulation models"""
    if family.outcomes is None:
        raise ValueError(f"family {family.name} declares no outcomes; there is no band to simulate")
    for entry in family.outcomes:
        if entry["level"] != SIMULATED_LEVEL or entry["metric"] not in SIMULATED_METRICS:
            raise ValueError(f"family {family.name}: reading {entry} is not a {SIMULATED_LEVEL} reading in "
                             f"{list(SIMULATED_METRICS)}; the simulation models only those")
    return [entry["target"] for entry in family.outcomes]


def ladder_identities(family) -> dict[str, tuple[int, int, int]]:
    """{target: (first, second, total)} reading positions of each target whose readings close a cycle in the graph of
    their contrasts' selectors (edge a -> b per reading), with log total = log first + log second.

    A target without a cycle keeps the exchangeable scheme and is not listed. A cycle is accepted only as exactly
    three readings of one metric and level over three selectors forming X -> Y, Y -> Z, X -> Z; any other cycle
    (a reading repeated or reversed, an orientation without the identity, more readings or selectors) raises, as
    does a ladder family with another target of more than one reading (one effect-correlation grid per family)."""
    identities = {}
    targets = list(dict.fromkeys(entry["target"] for entry in family.outcomes))
    for target in targets:
        positions = [position for position, entry in enumerate(family.outcomes) if entry["target"] == target]
        edges = {}
        for position in positions:
            contrast = family.contrast(family.outcomes[position]["contrast"])
            edges[position] = (contrast.a, contrast.b)
        nodes = sorted({node for edge in edges.values() for node in edge})
        parent = {node: node for node in nodes}

        def root(node):
            while parent[node] != node:
                node = parent[node]
            return node

        n_components = len(nodes)
        for a, b in edges.values():
            if root(a) != root(b):
                parent[root(a)] = root(b)
                n_components -= 1
        n_cycles = len(edges) - len(nodes) + n_components
        if n_cycles == 0:
            continue
        described = {position: f"{family.outcomes[position]['contrast']} ({a} vs {b})"
                     for position, (a, b) in edges.items()}
        if len(positions) != 3 or len(nodes) != 3 or n_cycles != 1:
            raise ValueError(f"family {family.name}, {target}: readings {list(described.values())} close "
                             f"{n_cycles} cycle(s) over {len(nodes)} selectors; only a three-reading ladder "
                             f"X/Y, Y/Z, X/Z has a simulation scheme")
        if len({(family.outcomes[position]["metric"], family.outcomes[position]["level"])
                for position in positions}) != 1:
            raise ValueError(f"family {family.name}, {target}: ladder readings {list(described.values())} mix "
                             f"metrics or levels; the identity needs one")
        found = None
        for total, (x, z) in edges.items():
            rest = [position for position in positions if position != total]
            for first, second in (rest, rest[::-1]):
                if edges[first][0] == x and edges[first][1] == edges[second][0] and edges[second][1] == z:
                    found = (first, second, total)
        if found is None:
            raise ValueError(f"family {family.name}, {target}: readings {list(described.values())} form a cycle "
                             f"for which log(X/Z) = log(X/Y) + log(Y/Z) does not hold")
        identities[target] = found
    if identities:
        mixed = [target for target in targets if target not in identities
                 and sum(entry["target"] == target for entry in family.outcomes) > 1]
        if mixed:
            raise ValueError(f"family {family.name}: ladder target(s) {sorted(identities)} next to target(s) {mixed} "
                             f"with several readings; one family cannot take both effect-correlation grids")
    return identities


def designs_with_phi(designs: dict, phi_label: str) -> dict:
    """The target designs as estimated, or with their week autocorrelation phi set to the number `phi_label`."""
    if phi_label == ESTIMATED:
        return designs
    return {target: coverage_simulation.TargetDesign(coverage_simulation.with_phi(design.components, float(phi_label)),
                                                     design.block_keys, design.week_labels, design.week_positions)
            for target, design in designs.items()}


def peak_rss_megabytes(who=resource.RUSAGE_SELF) -> float:
    """High-water resident set size in MiB (Linux reports ru_maxrss in KiB); RUSAGE_CHILDREN gives the largest
    single terminated and waited-for child, not a sum"""
    return resource.getrusage(who).ru_maxrss / 1024.0


def run_band_setting(task: dict) -> dict:
    """Band coverage run of one (family, set, phi, rho) setting, with its wall time and peak RSS; a top-level
    function so a process pool can run it."""
    started = time.time()
    summary, readings = coverage_simulation.band_coverage_run(task["designs"], task["reading_targets"], task["rho"],
                                                              task["n_reps"], task["n_resamples"], task["seed"],
                                                              task["identities"])
    return dict(key=dict({name: task[name] for name in ("family", "community_set", "phi_setting")},
                         effect_correlation_rho=task["rho"]), scheme=task["scheme"],
                phi_values={target: design.components.phi for target, design in task["designs"].items()},
                summary=summary, readings=readings, seconds=time.time() - started, peak_rss_mb=peak_rss_megabytes())


def admission_table(full: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """One row per (family, community set): the smallest coverage over the effect-correlation grid at the estimated
    phi with its MCSE, and whether the coverage rule holds for it. `n_reps` is the smallest number of defined
    replications over the grid (conservative: a setting with undefined replications lowers it, and below the rule's
    min_reps the rule fails and its fallback applies), `n_undefined` the largest number of undefined ones. A setting
    whose coverage is not defined (every replication undefined) raises."""
    rows = []
    for (name, community_set), group in full.groupby(["family", "community_set"], sort=False):
        estimated = group[group.phi_setting == ESTIMATED]
        if estimated.empty:
            raise ValueError(f"{name}@{community_set}: no `{ESTIMATED}` phi setting; the admission is read there")
        undefined = estimated[~np.isfinite(estimated.coverage.astype(float))]
        if not undefined.empty:
            raise ValueError(f"{name}@{community_set}: coverage undefined at effect correlation "
                             f"{undefined.effect_correlation_rho.tolist()} ({undefined.n_undefined.tolist()} of "
                             f"{undefined.n_reps_run.tolist()} replications undefined); no admission value")
        at_min = estimated.loc[estimated.coverage.idxmin()]
        n_reps = int(estimated.n_reps.min())
        holds = family_evaluation.band_coverage_rule_holds(float(at_min.coverage), float(at_min.mcse), n_reps, rule)
        rows.append(dict(family=name, community_set=community_set, coverage=float(at_min.coverage),
                         mcse=float(at_min.mcse), n_reps=n_reps, n_undefined=int(estimated.n_undefined.max()),
                         effect_correlation_rho_at_min=float(at_min.effect_correlation_rho), phi=ESTIMATED,
                         holds=bool(holds), phi_values=estimated.phi_values.iloc[0],
                         m=int(estimated.n_readings.iloc[0]), reading_targets=estimated.reading_targets.iloc[0],
                         scheme=estimated.scheme.iloc[0] if "scheme" in estimated else
                         coverage_simulation.EXCHANGEABLE_SCHEME))
    columns = ["family", "community_set", "coverage", "mcse", "n_reps", "n_undefined",
               "effect_correlation_rho_at_min", "phi", "holds", "phi_values", "m", "reading_targets", "scheme"]
    return pd.DataFrame(rows)[columns]


def band_coverage_lines(admission: pd.DataFrame) -> list[str]:
    """`--band_coverage FAMILY@SET=COVERAGE,MCSE,N_REPS,M,FAMILIES_SHA12,RULE_SHA12` per row (M the readings
    simulated, the hashes the leading 12 hex digits of the sha256 of the families and rule files, columns of the
    admission table), floats at full precision; evaluate_families.py checks M and both hashes. A row without a
    defined coverage raises (`admission_table` already refuses it)."""
    lines = []
    for row in admission.itertuples():
        if not np.isfinite(row.coverage):
            raise ValueError(f"{row.family}@{row.community_set}: coverage undefined; no --band_coverage line")
        lines.append(f"--band_coverage {row.family}@{row.community_set}={float(row.coverage)!r},{float(row.mcse)!r},"
                     f"{int(row.n_reps)},{int(row.m)},{row.families_sha12},{row.rule_sha12}")
    return lines


def run_family_band(arguments, argv_record: list[str], started: float) -> int:
    """Runs the --family_band mode: calibrates each community set, simulates every (family, set, phi, rho) setting,
    and writes band_coverage.csv, band_coverage_args.txt, band_coverage_full.csv, band_coverage_readings.csv,
    components.csv, probe.csv, provenance.json and summary.md; returns the exit code."""
    families_path = resolve_path(arguments.families)
    families, meta = family_evaluation.load_families(families_path)
    unknown = sorted(set(arguments.family) - set(families))
    if unknown:
        raise ValueError(f"unknown families {unknown}; {arguments.families} defines {sorted(families)}")
    unknown_sets = sorted(set(arguments.community_set) - set(meta["community_sets"]))
    if unknown_sets:
        raise ValueError(f"unknown community sets {unknown_sets}; {arguments.families} defines "
                         f"{sorted(meta['community_sets'])}")
    if ESTIMATED not in arguments.phi:
        raise ValueError(f"--phi must contain `{ESTIMATED}`: the admission value is read at the estimated phi")
    rule = family_evaluation.load_coverage_rule(resolve_path(arguments.tuning_rule))
    reading_targets = {name: family_reading_targets(families[name]) for name in arguments.family}
    identities = {name: ladder_identities(families[name]) for name in arguments.family}
    schemes = {name: coverage_simulation.IDENTITY_SCHEME if identities[name] else coverage_simulation.EXCHANGEABLE_SCHEME
               for name in arguments.family}
    targets_needed = sorted({target for targets in reading_targets.values() for target in targets})
    calibration_names = {target: f"{arguments.calibration_contrast}_{target}" for target in targets_needed}
    missing = sorted(name for name in calibration_names.values() if name not in CONTRASTS)
    if missing:
        raise ValueError(f"no calibration contrast {missing}; choose a prefix with one contrast per target in "
                         f"{list(CONTRASTS)}")
    admitted_all = pd.read_csv(arguments.admitted_csv)
    block_ids = score_benchmark.load_block_ids(admitted_all)
    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    component_rows, designs_by_set, calibration_seconds, communities_record = [], {}, {}, {}
    for community_set in arguments.community_set:
        set_started = time.time()
        communities_by_target = resolve_communities(arguments, community_set, admitted_all)
        groups = sorted({CONTRASTS[name]["group"] for name in calibration_names.values()})
        by_group, common_start, _ = calibration_specs(arguments, communities_by_target, groups)
        designs_by_set[community_set] = {}
        communities_record[community_set] = {}
        for target, name in calibration_names.items():
            calibration = contrast_calibration(CONTRASTS[name], by_group, block_ids)
            outside = sorted(set(calibration["community_ids"]) - set(communities_by_target[target]))
            if outside:
                raise ValueError(f"{name} on {community_set}: communities {outside} are not in the set")
            absent = sorted(set(communities_by_target[target]) - set(calibration["community_ids"]))
            if absent:
                LOGGER.warning("%s on %s: set members %s have no finite week log ratio and are not simulated",
                               name, community_set, absent)
            designs_by_set[community_set][target] = calibration["design"]
            communities_record[community_set][target] = dict(set_members=communities_by_target[target],
                                                             simulated=calibration["community_ids"])
            component_rows.append(dict(community_set=community_set, **component_row(name, calibration),
                                       n_set_members=len(communities_by_target[target]),
                                       n_set_members_not_simulated=len(absent)))
        calibration_seconds[community_set] = time.time() - set_started
    components = pd.DataFrame(component_rows)
    components.to_csv(out_dir / "components.csv", index=False)

    tasks = []
    for name in arguments.family:
        for community_set in arguments.community_set:
            designs = {target: designs_by_set[community_set][target] for target in set(reading_targets[name])}
            for phi_label in arguments.phi:
                for rho in arguments.rho_base if identities[name] else arguments.rho:
                    tasks.append(dict(family=name, community_set=community_set, phi_setting=phi_label, rho=rho,
                                      scheme=schemes[name], identities=identities[name],
                                      designs=designs_with_phi(designs, phi_label),
                                      reading_targets=reading_targets[name], n_reps=arguments.n_reps,
                                      n_resamples=families[name].n_resamples, seed=arguments.seed))
    if arguments.n_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=arguments.n_workers) as pool:
            outcomes = list(pool.map(run_band_setting, tasks))
    else:
        outcomes = [run_band_setting(task) for task in tasks]

    full_rows, reading_frames = [], []
    for outcome in outcomes:
        phi_values = ";".join(f"{target}={value!r}" for target, value in sorted(outcome["phi_values"].items()))
        targets = outcome["readings"].target.tolist()
        full_rows.append(dict(outcome["key"], scheme=outcome["scheme"], phi_values=phi_values, reading_targets=" ".join(targets),
                              **outcome["summary"], seconds=round(outcome["seconds"], 3),
                              peak_rss_mb=round(outcome["peak_rss_mb"], 1)))
        reading_frames.append(outcome["readings"].assign(**outcome["key"]))
    full = pd.DataFrame(full_rows)
    full.drop(columns=["seconds", "peak_rss_mb"]).to_csv(out_dir / "band_coverage_full.csv", index=False)
    readings = pd.concat(reading_frames, ignore_index=True)
    key_columns = ["family", "community_set", "phi_setting", "effect_correlation_rho"]
    readings = readings[key_columns + [column for column in readings.columns if column not in key_columns]]
    readings.to_csv(out_dir / "band_coverage_readings.csv", index=False)
    admission = admission_table(full, rule).assign(families_sha12=file_sha256(families_path)[:12],
                                                   rule_sha12=file_sha256(resolve_path(arguments.tuning_rule))[:12])
    admission.to_csv(out_dir / "band_coverage.csv", index=False)
    lines = band_coverage_lines(admission)
    (out_dir / "band_coverage_args.txt").write_text("".join(line + "\n" for line in lines))

    peak_main = peak_rss_megabytes()
    peak_children = peak_rss_megabytes(resource.RUSAGE_CHILDREN)
    peak_scope = ("peak_rss_mb: largest high-water mark of the worker process that ran a setting; main and largest "
                  "child in their own columns; a sum over workers is not measured" if arguments.n_workers > 1 else
                  "peak_rss_mb: main process high-water mark (no workers)")
    probe_rows = []
    for (name, community_set), group in full.groupby(["family", "community_set"], sort=False):
        simulation_seconds = float(group.seconds.sum())
        probe_rows.append(dict(
            family=name, community_set=community_set, n_reps=arguments.n_reps, n_settings=len(group),
            n_readings=int(group.n_readings.iloc[0]), n_resamples=families[name].n_resamples,
            calibration_seconds=round(calibration_seconds[community_set], 2),
            simulation_seconds=round(simulation_seconds, 2),
            seconds_per_replication_and_setting=round(simulation_seconds / (arguments.n_reps * len(group)), 4),
            peak_rss_mb=round(float(group.peak_rss_mb.max()), 1), peak_rss_main_mb=round(peak_main, 1),
            peak_rss_largest_child_mb=round(peak_children, 1), peak_rss_scope=peak_scope))
    probe = pd.DataFrame(probe_rows)
    probe.to_csv(out_dir / "probe.csv", index=False)
    for row in probe_rows:
        print(json.dumps(row))

    provenance = provenance_writer.write_sidecar(
        out_dir / "provenance.json", argv=argv_record, mode="family_band", **input_tables_record(arguments),
        denominators=denominator_sources(arguments.denominators_csv), families_file=str(arguments.families),
        families_file_sha256=file_sha256(families_path), rule_file=str(arguments.tuning_rule),
        rule_file_sha256=file_sha256(resolve_path(arguments.tuning_rule)), coverage_rule=rule,
        families=arguments.family,
        community_sets=arguments.community_set, communities=communities_record,
        calibration_contrasts=calibration_names, predictions_dir=str(arguments.predictions_dir),
        common_start=None if common_start is None else common_start.isoformat(),
        roster_window=arguments.roster_window, normalisation=arguments.normalisation, phi_settings=arguments.phi,
        effect_correlation_rho_grid=arguments.rho, effect_correlation=EFFECT_CORRELATION_CONVENTION,
        effect_correlation_rho_base_grid=arguments.rho_base, ladder_identity=LADDER_IDENTITY_CONVENTION,
        schemes=schemes, ladder_identities={name: {target: dict(zip(("first", "second", "total"), positions))
                                                   for target, positions in found.items()}
                                            for name, found in identities.items() if found}, n_reps=arguments.n_reps,
        n_resamples={name: families[name].n_resamples for name in arguments.family}, seed=arguments.seed,
        replication_seeds="child r of numpy SeedSequence(seed): data from default_rng(child), joint draw seed "
                          "child.generate_state(1)[0]",
        band="intervals.joint_draw_counts (iid) + union_columns + two_way_statistic + sup_t_band_detailed "
             "(quantile method higher), as family_evaluation.evaluate_outcomes",
        n_workers=arguments.n_workers, elapsed_seconds=round(time.time() - started, 1))
    sections = [
        "# Simulated coverage of the family sup-t bands\n",
        f"families file `{arguments.families}`, rule `{arguments.tuning_rule}` (coverage rule {rule}), "
        f"{arguments.n_reps} replications, seed {arguments.seed}, calibration `{arguments.calibration_contrast}`, "
        f"common start `{provenance['common_start']}`\n",
        EFFECT_CORRELATION_CONVENTION + "\n", LADDER_IDENTITY_CONVENTION + "\n",
        "Schemes: " + ", ".join(f"`{name}` {scheme}" for name, scheme in schemes.items()) + "\n",
        "## Admission (smallest coverage over the effect-correlation grid at the estimated phi)\n", score_benchmark.markdown_table(admission),
        "## All settings\n", score_benchmark.markdown_table(full.drop(columns=["seconds", "peak_rss_mb"])),
        "## Components\n", score_benchmark.markdown_table(components),
        "## Probe\n", score_benchmark.markdown_table(probe),
    ]
    (out_dir / "summary.md").write_text("\n".join(sections))
    LOGGER.info("written %s", out_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Runs the pointwise mode, or the --family_band mode; returns the exit code."""
    arguments = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = time.time()
    argv_record = list(argv if argv is not None else sys.argv[1:])
    if arguments.family_band:
        return run_family_band(arguments, argv_record, started)
    admitted_all = pd.read_csv(arguments.admitted_csv)
    communities_by_target = resolve_communities(arguments, arguments.communities, admitted_all)
    union = sorted({community for members in communities_by_target.values() for community in members})
    block_ids = score_benchmark.load_block_ids(admitted_all[admitted_all.community_id.isin(union)])
    groups = sorted({CONTRASTS[name]["group"] for name in arguments.contrasts})
    by_group, common_start, n_rows = calibration_specs(arguments, communities_by_target, groups)

    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_reference = arguments.communities == "all" and arguments.common_start == "2025-06-04"
    component_rows, tasks, reference_differences = [], [], {}
    for name in arguments.contrasts:
        definition = CONTRASTS[name]
        calibration = contrast_calibration(definition, by_group, block_ids)
        if check_reference and definition["reference_row"]:
            reference_dir = pathlib.Path(path_for_target(arguments.reference_evaluation_dir, definition["target"]))
            reference_differences[name] = check_against_reference(reference_dir, definition,
                                                                  float(calibration["spec"].d.mean()))
            if reference_differences[name] > REFERENCE_TOLERANCE:
                raise ValueError(f"{name}: mean log ratio differs from the main evaluation table by "
                                 f"{reference_differences[name]:.3g}")
        component_rows.append(component_row(name, calibration))
        block_index = np.unique(calibration["design"].block_keys, return_inverse=True)[1]
        for phi_label in arguments.phi:
            setting = (calibration["components"] if phi_label == ESTIMATED
                       else coverage_simulation.with_phi(calibration["components"], float(phi_label)))
            tasks.append((name, phi_label, setting, block_index, calibration["design"].week_positions,
                          arguments.interval_methods, arguments.n_reps, arguments.n_resamples, arguments.seed))
    pd.DataFrame(component_rows).to_csv(out_dir / "components.csv", index=False)

    if arguments.n_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=arguments.n_workers) as pool:
            outcomes = list(pool.map(run_setting, tasks))
    else:
        outcomes = [run_setting(task) for task in tasks]
    true_values = {row["contrast"]: row["true_value"] for row in component_rows}
    coverage = pd.concat([result.assign(contrast=name, phi_setting=phi_label, phi=phi, true_value=true_values[name])
                          for name, phi_label, phi, result in outcomes], ignore_index=True)
    coverage = coverage[["contrast", "phi_setting", "phi", "method", "coverage", "mc_se", "mean_log_width",
                         "median_width_ratio_to_two_way", "n_reps", "n_undefined", "true_value"]]
    coverage.to_csv(out_dir / "coverage.csv", index=False)

    same_for_all = all(members == union for members in communities_by_target.values())
    provenance = provenance_writer.write_sidecar(
        out_dir / "evaluation_provenance.json", argv=argv_record, **input_tables_record(arguments),
        denominators=denominator_sources(arguments.denominators_csv), communities=union if same_for_all else communities_by_target, community_setting=arguments.communities,
        common_start=None if common_start is None else common_start.isoformat(),
        predictions_dir=str(arguments.predictions_dir), n_index_rows_read=n_rows,
        roster_window=arguments.roster_window, normalisation=arguments.normalisation,
        arms={group: CALIBRATION_GROUPS[group] for group in groups},
        tiers=[inference.ANALYSIS_TIER, inference.FORECAST_TIER], contrasts=arguments.contrasts,
        reference_evaluation_dir=str(arguments.reference_evaluation_dir),
        reference_mean_log_ratio_max_abs_difference=reference_differences or None,
        reference_unchecked=[name for name in arguments.contrasts if not CONTRASTS[name]["reference_row"]],
        phi_settings=arguments.phi, methods=arguments.interval_methods, n_reps=arguments.n_reps,
        n_resamples=arguments.n_resamples, seed=arguments.seed, elapsed_seconds=round(time.time() - started, 1))
    sections = [
        "# Coverage of the interval methods (calibrated to the main evaluation)\n",
        f"communities `{arguments.communities}` {provenance['communities']}, common start "
        f"`{provenance['common_start']}`, {arguments.n_reps} replications, "
        f"{arguments.n_resamples} resamples, seed {arguments.seed}; nominal level 0.95\n",
        "## Components\n", score_benchmark.markdown_table(pd.DataFrame(component_rows)),
        "## Coverage\n", score_benchmark.markdown_table(coverage),
    ]
    (out_dir / "summary.md").write_text("\n".join(sections))
    LOGGER.info("written %s", out_dir)
    print(json.dumps(dict(reference_differences=reference_differences, elapsed_seconds=provenance["elapsed_seconds"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
