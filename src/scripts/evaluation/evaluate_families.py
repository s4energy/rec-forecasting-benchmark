"""Evaluate the families of cell selectors declared in a families YAML (`--families`).

Each family is scored on its own intersection sample: the (community, origin) keys that every selector
covers and none failed at, after the common start. Selectors may differ in arm, tier, window,
normalisation and predictions directory; composites take lead days from different selectors. Only the
cells of the selectors are read, one table at a time, and a community without a selector cell is refused.
Without `--denominators_csv` the denominators are computed from the community series of the data root set by
`--data_root`, else `BENCHMARK_DATA_ROOT`.

Outputs under --output_dir/<family>/:
- always: `estimates.csv`, `per_community.csv`, `selector_geomean.csv`, `sample_log.csv`, `failed_cells.csv`,
  `read_log.csv`, `denominators.csv`, `evaluation_provenance.json`, `summary.md`;
- when declared: `by_quarter.csv`, `identity_checks.csv`, `recovered_share.csv`, `outcome.csv`;
- when the family declares `outcomes` and `band`: `outcomes.csv` (one row per primary reading with its band limits,
  gain / loss / null reading and tier dependence) and `band.csv` (the band of the family with the counts of readings
  and draws it used). In `outcomes.csv`, `reading` and `reported_reading` are the band reading; `reading_wording` is
  `descriptive` where `inferential` is False (no gain / loss wording), else `reported_reading`;
- with --crosscheck_evaluation_dir: `crosscheck.csv`;
- with --size_strata_csv: `strata.csv`, the family's estimates per size stratum of the rule's `strata.size` (variable
  and cuts from --tuning_rule; the table needs `community_id` and that variable), the same estimator restricted to the
  stratum's communities. Point estimates only: interval columns are kept but flagged
  `interval_flag = descriptive_only` next to `n_blocks`, summary.md prints no strata intervals, and bands and outcomes
  are not stratified; a stratum with fewer than two communities of a target gets NaN and a reason. Without
  --size_strata_csv no output changes.

--band_coverage FAMILY@SET=COVERAGE,MCSE,N_REPS,M,FAMILIES_SHA12,RULE_SHA12 hands in the simulated coverage of the
family band for the community set (the value of --communities) it was simulated on: its Monte Carlo error, the
number of replications, the number of readings simulated and the first 12 hex digits of the sha256 of the families
file and the rule file of the simulation (the lines of simulate_interval_coverage.py's band_coverage_args.txt). M
must equal the family's declared outcomes and both hashes the files of this run, else the line is refused. Failing
the coverage rule (the coverage_rule block of --tuning_rule, read only when --band_coverage is given: fewer than
min_reps replications, or coverage + z * MCSE below the floor) replaces the sup-t band by the Bonferroni band.

Exit codes: 1 nothing to score; 2 a community lacks a selector cell; 3 an identity check came out the other way
round (its table is still written); 4 a selector lacks a declared seed, the two sides of a contrast carry different
seed sets, or the declared seeds of one selector cover different origins in a community; 5 (n-guard, no bypass) the
communities scored per target are not the requested set (the members of the YAML community set, the explicit ids,
or every admitted community for `all`): a member not admitted, a community without a common origin, one failing the
denominator floor or a degenerate one; only the provenance (status `refused_n_guard`) is written.

Every run writes `evaluation_provenance.json` twice: first with status `running` and the hashes of its inputs, last
with status `complete` (other status: the reason it stopped). It carries the commit and the dirty flag over `src/`
and `config/` including untracked files, the sha256 of the families file, rule, admitted csv, denominators csv,
strata csv and the cell indexes read, and the expected and scored community count per target (also in summary.md).
"""

import argparse
import hashlib
import logging
import math
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import evaluation_io, family_evaluation, scoring
from rec_forecasting_benchmark.benchmark.run import provenance_writer
from rec_forecasting_benchmark.benchmark.run.data_loading import set_data_root
from scripts.evaluation import score_benchmark
from rec_forecasting_benchmark.utils.cli_lists import joined_list

LOGGER = logging.getLogger("evaluate_families")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_FAMILIES = "config/journal_benchmark/families/roster_families.yaml"
DEFAULT_ADMITTED = "outputs/admitted_communities.csv"
DEFAULT_RULE = "config/journal_benchmark/tuning/tuning_rule.yaml"
FAMILY_START = "family"


def parse_arguments(argv):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", default=DEFAULT_FAMILIES, help="families YAML")
    parser.add_argument("--family", action="append", required=True, help="family name; repeatable")
    parser.add_argument("--output_dir", required=True, help="directory of the family outputs")
    parser.add_argument("--communities", nargs="+", default="all",
                        help="all | a community set of the YAML | community ids, space or comma separated")
    parser.add_argument("--common_start", default=FAMILY_START,
                        help="first origin, inclusive: none | YYYY-MM-DD (origin day, 00:00 Europe/Vienna); default: "
                             "the family's own "
                             "setting")
    parser.add_argument("--admitted_csv", default=DEFAULT_ADMITTED,
                        help="admission table of build_admitted_communities.py")
    parser.add_argument("--size_strata_csv", default=None,
                        help="table with community_id and the rule's strata.size.variable; writes strata.csv per "
                             "family")
    parser.add_argument("--tuning_rule", default=DEFAULT_RULE,
                        help="rule file: its coverage_rule block judges --band_coverage, its strata.size the size "
                             "strata")
    parser.add_argument("--denominators_csv", default=None,
                        help="frozen denominator table; computed from the community series when omitted")
    parser.add_argument("--crosscheck_evaluation_dir", default=None,
                        help="output directory of an evaluate_benchmark.py run to compare weather_cost/roster rows "
                             "against")
    parser.add_argument("--source", action="append", default=[], metavar="NAME=PATH",
                        help="override a predictions directory of the YAML; repeatable")
    parser.add_argument("--band_coverage", action="append", default=[],
                        metavar="FAMILY@SET=COVERAGE,MCSE,N_REPS,M,FAMILIES_SHA12,RULE_SHA12",
                        help="simulated simultaneous coverage of a family's band on a community set (as given to "
                             "--communities), its Monte Carlo error, the replications, the readings simulated and the "
                             "hashes of the simulation's families and rule files; repeatable")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; overrides BENCHMARK_DATA_ROOT")
    arguments = parser.parse_args(argv)
    arguments.communities = joined_list(arguments.communities)
    return arguments
def parse_band_coverage(items: list[str], families: dict, families_sha256: str = "", rule_sha256: str = "",
                        ) -> tuple[dict[tuple[str, str], tuple[float, float, int]], dict[str, dict]]:
    """Coverage per (family, set) and the coverage record per line. M is checked against the family's declared
    outcomes, FAMILIES_SHA12 and RULE_SHA12 against the leading digits of the given hashes of the files this run
    uses; a mismatch raises."""
    coverage_by_key, handover = {}, {}
    expected = "--band_coverage expects FAMILY@SET=COVERAGE,MCSE,N_REPS,M,FAMILIES_SHA12,RULE_SHA12"
    for item in items:
        key, _, values = item.partition("=")
        name, _, community_set = key.partition("@")
        parts = values.split(",")
        try:
            coverage, mcse = (float(part) for part in parts[:2]) if len(parts) == 6 else (math.nan, math.nan)
            n_reps = int(parts[2]) if len(parts) == 6 else 0
            m = int(parts[3]) if len(parts) == 6 else None
        except ValueError:
            coverage, mcse, n_reps, m = math.nan, math.nan, 0, None
        if (name not in families or not community_set.strip() or not (0.0 <= coverage <= 1.0)
                or not (math.isfinite(mcse) and mcse >= 0.0) or n_reps < 1 or m is None):
            raise ValueError(f"{expected} with FAMILY one of "
                             f"{sorted(families)}, SET non-empty, COVERAGE in [0, 1], MCSE >= 0, N_REPS and M "
                             f"positive integers, got {item!r}")
        if (name, community_set) in coverage_by_key:
            raise ValueError(f"--band_coverage names {name!r} on {community_set!r} twice; give one coverage per "
                             f"family and community set")
        record = dict(value=values, coverage=coverage, mcse=mcse, n_reps=n_reps)
        declared = len(families[name].outcomes or [])
        families_sha12, rule_sha12 = parts[4].strip(), parts[5].strip()
        if m != declared:
            raise ValueError(f"--band_coverage {item!r}: simulated {m} readings, the family declares {declared}")
        if families_sha12 != families_sha256[:12]:
            raise ValueError(f"--band_coverage {item!r}: simulated on families file {families_sha12}, this run "
                             f"reads {families_sha256[:12]}")
        if rule_sha12 != rule_sha256[:12]:
            raise ValueError(f"--band_coverage {item!r}: simulated under rule file {rule_sha12}, this run "
                             f"reads {rule_sha256[:12]}")
        record.update(checked=True, m=m, families_sha12=families_sha12, rule_sha12=rule_sha12)
        coverage_by_key[(name, community_set)] = (coverage, mcse, n_reps)
        handover[f"{name}@{community_set}"] = record
    return coverage_by_key, handover


def resolve_path(value) -> pathlib.Path:
    """`value` as a path; a relative path is resolved against the repository root, not the working directory."""
    path = pathlib.Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_sources(declared: dict, overrides: list[str]) -> dict[str, pathlib.Path]:
    """Predictions directory per source name: the YAML's `sources:`, replaced by the `--source NAME=PATH` overrides;
    an unknown name or an empty path raises."""
    sources = {name: resolve_path(path) for name, path in declared.items()}
    for item in overrides:
        name, _, path = item.partition("=")
        if name not in sources or not path:
            raise ValueError(f"--source expects NAME=PATH with NAME one of {sorted(sources)}, got {item!r}")
        sources[name] = resolve_path(path)
    return sources


def summary_text(family, result: dict, provenance: dict) -> str:
    """Markdown summary of one family: selectors read, expanded contrasts, failed cells, common sample, geometric
    means and estimates, plus the n-guard, band, outcome, quarter, identity-check, crosscheck and size-strata tables
    that the result holds (strata without interval columns)."""
    table = score_benchmark.markdown_table
    contrasts = pd.DataFrame([dict(contrast=c.name, kind=c.kind, a=c.a, b=c.b, levels=" ".join(c.levels),
                                   metrics=" ".join(c.metrics)) for c in family.contrasts])
    columns = ["contrast", "target", "lead_day", "metric", "n_communities", "n_a_lower", "ratio", "ci_low_two_way",
               "ci_high_two_way", "not_applicable", "reason",
               "device_mismatch"]
    estimates = result["estimates"]
    shown = estimates[[column for column in columns if column in estimates.columns]]
    sections = [
        f"# Family {family.name}\n", family.description + "\n",
        f"common start `{provenance['common_start']}`, communities {provenance['communities']}, "
        f"intervals {list(family.interval_methods)} with {family.n_resamples} resamples, seed {family.seed}\n",
        "## Selectors read\n", table(result["read_log"]),
        "## Expanded contrasts\n", table(contrasts),
        "## Failed cells\n", table(result["failed_cells"]),
        "## Common sample\n", table(pd.DataFrame(result["sample_log"])),
        "## Geometric mean across communities\n", table(result["selector_geomean"]),
        "## Estimates\n", table(shown),
    ]
    if "n_guard" in result:
        sections.insert(5, "## Communities scored (n-guard)\n")
        sections.insert(6, table(result["n_guard"]))
    if len(result.get("band", ())):
        sections.append("Only readings with inferential=True are findings; all others describe the sample.\n")
        band = result["band"]
        if not band.family_complete.all():
            sections.append(f"The band is over {int(band.n_readings_used.iloc[0])} of {int(band.n_readings.iloc[0])} "
                            f"readings (see band.csv, column exclusion_reason).\n")
    for name, title in (("recovered_share", "Recovered share"), ("outcome", "Primary outcome"),
                        ("outcomes", "Primary readings"), ("band", "Family band"),
                        ("by_quarter", "By quarter"), ("identity_checks", "Identity checks"),
                        ("crosscheck", "Crosscheck against evaluate_benchmark"),
                        ("strata", "Size strata (point estimates only; intervals in strata.csv are descriptive_only, "
                                   "bands and outcomes are not stratified)")):
        if name in result and len(result[name]):
            frame = result[name]
            if name == "strata":
                frame = frame.drop(columns=[column for column in frame.columns
                                            if column.startswith(("ci_low", "ci_high")) or column == "interval_primary"
                                            or column.endswith("_dropped_community_draws")])
            sections += [f"## {title}\n", table(frame)]
    return "\n".join(sections)


def selector_geomean_table(all_scores: pd.DataFrame, family) -> pd.DataFrame:
    """MASE/nRMSE/R2 aggregate of `scoring.aggregate_across_communities`; a family that declares MAE also gets the
    geometric mean of the per-community MAE (`mae_geomean`, `n_communities_mae`) on the same groups"""
    table = scoring.aggregate_across_communities(all_scores)
    if not any("mae" in contrast.metrics for contrast in family.contrasts):
        return table
    scores = scoring.drop_degenerate_communities(all_scores)
    keys = [key for key in ["target", "arm", "tier", "window", scoring.NORMALISATION_COLUMN, "lead_day",
                            scoring.ALIAS_COLUMN, "seed"] if key in scores.columns]
    rows = []
    for key_values, group in scores.groupby(keys, observed=True, sort=True):
        key_values = key_values if isinstance(key_values, tuple) else (key_values,)
        value, count = scoring.geometric_mean_with_count(group["mae"])
        rows.append(dict(zip(keys, key_values), mae_geomean=value, n_communities_mae=count))
    mae = pd.DataFrame(rows)
    return table.merge(mae, on=keys, how="left")


def evaluate_family(family, sources: dict, communities_by_target: dict, admitted: pd.DataFrame, block_ids,
                    common_start_setting: str, denominators_csv: str | None, crosscheck_dir: str | None,
                    band_coverage: tuple[float, float, int] | None = None, community_set: str = "",
                    coverage_rule: dict | None = None, size_strata: tuple[pd.DataFrame, dict] | None = None,
                    requested_by_target: dict | None = None) -> dict:
    """All tables of one family; raises `CommunityCoverageError`, `SeedSetMismatchError` and `IdentityCheckError`;
    `requested_by_target` adds `n_guard`, the expected and scored community count per target (checked by the caller)"""
    setting = family.common_start if common_start_setting == FAMILY_START else common_start_setting
    if setting == evaluation_io.AUTO_START:
        raise ValueError("a family has no control arm to resolve --common_start auto; give none or a date")
    common_start = evaluation_io.resolve_common_start(setting, [], "")
    stats, read_log = family_evaluation.read_family_statistics(family, sources, communities_by_target)
    stats = family_evaluation.with_composites(stats, family)
    stats = family_evaluation.restrict_to_start(stats, common_start)
    result = dict(read_log=read_log, common_start=common_start, stats_rows=len(stats))
    failed_cells = family_evaluation.failed_shares_from_statistics(stats)
    result["failed_cells"] = failed_cells
    if stats.empty:
        result["empty"] = True
        return result
    community_targets = [tuple(row)
                         for row in stats[["community_id", "target"]].drop_duplicates().itertuples(index=False)]
    denominators = score_benchmark.load_denominators(community_targets, denominators_csv)
    result["denominators"] = denominators
    samples, scores, sample_log, excluded = {}, {}, [], {}
    for target in family.targets:
        excluded[target] = family_evaluation.excluded_labels(failed_cells, family, target)
        labels = [label for label in family.sample_labels() if label not in excluded[target]]
        samples[target], report = family_evaluation.family_sample(stats, labels, target)
        report["excluded"] = " ".join(excluded[target])
        sample_log.append(report)
        scores[target] = family_evaluation.family_scores(samples[target], denominators, admitted)
    result.update(samples=samples, scores_by_target=scores, sample_log=sample_log)
    populated = [frame for frame in scores.values() if len(frame)]
    if not populated:
        result["empty"] = True
        return result
    all_scores = pd.concat(populated, ignore_index=True)
    result["per_community"] = all_scores
    if requested_by_target is not None:
        labels_by_target = {target: [label for label in family.sample_labels() if label not in excluded[target]]
                            for target in family.targets}
        result["n_guard"] = family_evaluation.community_count_table(
            requested_by_target, family_evaluation.scored_communities(scores, labels_by_target))
    result["selector_geomean"] = selector_geomean_table(all_scores, family)
    devices = family_evaluation.devices_by_label(read_log, family)
    result["estimates"] = estimates = family_evaluation.estimate_contrasts(
        scores, samples, family, block_ids, excluded, devices)
    result["by_quarter"] = family_evaluation.by_quarter(samples, family, denominators) \
        if any(contrast.by_quarter for contrast in family.contrasts) else pd.DataFrame()
    if family.recovered_share is not None:
        result["recovered_share"] = family_evaluation.recovered_share(scores, samples, family, block_ids, estimates)
    if family.outcome is not None:
        result["outcome"] = family_evaluation.evaluate_outcome(
            estimates, result.get("recovered_share", pd.DataFrame()), failed_cells, family)
    if family.outcomes is not None:
        result["outcomes"], result["band"] = family_evaluation.evaluate_outcomes(
            estimates, scores, samples, family, block_ids, band_coverage, community_set, coverage_rule)
    if crosscheck_dir is not None:
        result["crosscheck"] = family_evaluation.crosscheck(estimates, crosscheck_dir)
    if size_strata is not None:
        strata, definition = size_strata
        stratum_of = family_evaluation.size_stratum_of(strata, definition, all_scores.community_id.unique())
        result["strata"] = family_evaluation.estimates_by_size_stratum(
            scores, samples, family, block_ids, stratum_of, definition, denominators, admitted, excluded, devices)
    return result


def write_family(out_dir: pathlib.Path, family, result: dict, provenance: dict) -> None:
    """Writes the CSV tables of one family result into `out_dir`, and `summary.md` when there are estimates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result["read_log"].to_csv(out_dir / "read_log.csv", index=False)
    result["failed_cells"].to_csv(out_dir / "failed_cells.csv", index=False)
    if "denominators" in result:
        result["denominators"].to_csv(out_dir / "denominators.csv", index=False)
    if "sample_log" in result:
        pd.DataFrame(result["sample_log"]).to_csv(out_dir / "sample_log.csv", index=False)
    for key, file_name in (("estimates", "estimates.csv"), ("per_community", "per_community.csv"),
                           ("selector_geomean", "selector_geomean.csv"), ("by_quarter", "by_quarter.csv"),
                           ("identity_checks", "identity_checks.csv"), ("recovered_share", "recovered_share.csv"),
                           ("outcome", "outcome.csv"), ("outcomes", "outcomes.csv"), ("band", "band.csv"),
                           ("crosscheck", "crosscheck.csv"), ("strata", "strata.csv")):
        if key in result and (len(result[key]) or key in ("identity_checks", "strata")):
            result[key].to_csv(out_dir / file_name, index=False)
    if "estimates" in result:
        (out_dir / "summary.md").write_text(summary_text(family, result, provenance))


def main(argv: list[str] | None = None) -> int:
    """Evaluates each requested family and writes its outputs; returns the exit code."""
    arguments = parse_arguments(argv)
    if arguments.data_root:
        set_data_root(arguments.data_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    argv_record = list(argv if argv is not None else sys.argv[1:])
    families_path = resolve_path(arguments.families)
    # read and hashed from the same path, anchored like the other inputs
    denominators_csv = None if arguments.denominators_csv is None else str(resolve_path(arguments.denominators_csv))
    families, meta = family_evaluation.load_families(families_path)
    unknown = sorted(set(arguments.family) - set(families))
    if unknown:
        raise ValueError(f"unknown families {unknown}; the YAML defines {sorted(families)}")
    sources = resolve_sources(meta["sources"], arguments.source)
    rule_path = resolve_path(arguments.tuning_rule)
    rule_sha256 = hashlib.sha256(rule_path.read_bytes()).hexdigest()
    families_sha256 = hashlib.sha256(families_path.read_bytes()).hexdigest()
    band_coverage, handover = parse_band_coverage(arguments.band_coverage, families, families_sha256, rule_sha256)
    without_outcomes = sorted({name for name, _ in band_coverage if families[name].outcomes is None})
    if without_outcomes:
        raise ValueError(f"--band_coverage for {without_outcomes}: the families have no outcomes and no band")
    other_sets = sorted(f"{name}@{community_set}" for name, community_set in band_coverage
                        if community_set != arguments.communities)
    if other_sets:
        raise ValueError(f"--band_coverage {other_sets} is for another community set than --communities "
                         f"{arguments.communities!r}; run that set separately")
    coverage_rule = family_evaluation.load_coverage_rule(rule_path) if arguments.band_coverage else None
    admitted_path = resolve_path(arguments.admitted_csv)
    admitted = pd.read_csv(admitted_path)
    block_ids = score_benchmark.load_block_ids(admitted)
    size_strata, strata_record = None, None
    if arguments.size_strata_csv is not None:
        definition = family_evaluation.size_strata_definition(rule_path)
        strata_path = resolve_path(arguments.size_strata_csv)
        size_strata = (pd.read_csv(strata_path), definition)
        strata_record = dict(strata_csv=str(strata_path), strata_csv_sha256=hashlib.sha256(strata_path.read_bytes())
                             .hexdigest(), rule=str(rule_path), rule_sha256=hashlib.sha256(rule_path.read_bytes())
                             .hexdigest(), **definition)
    input_hashes = dict(families_yaml_sha256=families_sha256, rule_sha256=rule_sha256,
                        admitted_csv=str(admitted_path), admitted_csv_sha256=provenance_writer.file_sha256(admitted_path),
                        denominators_csv=denominators_csv, denominators_csv_sha256=None
                        if denominators_csv is None else provenance_writer.file_sha256(denominators_csv),
                        strata_csv_sha256=None if strata_record is None else strata_record["strata_csv_sha256"])
    status = 0
    for name in arguments.family:
        family = families[name]
        out_dir = pathlib.Path(arguments.output_dir) / name
        communities_by_target = family_evaluation.parse_communities_setting(
            arguments.communities, family.targets, admitted, meta["community_sets"])
        requested_by_target = family_evaluation.requested_communities(
            arguments.communities, family.targets, admitted, meta["community_sets"])
        sources_used = {selector.source: sources[selector.source] for selector in family.selectors.values()}
        sidecar_path = out_dir / "evaluation_provenance.json"
        out_dir.mkdir(parents=True, exist_ok=True)
        running = dict(argv=argv_record, family=name, communities_setting=arguments.communities,
                       expected_n_by_target={target: len(ids) for target, ids in requested_by_target.items()},
                       inputs=input_hashes, cell_index_sha256=family_evaluation.cell_index_hashes(sources_used))
        provenance_writer.write_evaluation_sidecar(sidecar_path, "running", **running)
        identity_error = None
        try:
            result = evaluate_family(family, sources, communities_by_target, admitted, block_ids,
                                     arguments.common_start, denominators_csv,
                                     arguments.crosscheck_evaluation_dir,
                                     band_coverage.get((name, arguments.communities)), arguments.communities,
                                     coverage_rule, size_strata, requested_by_target)
            if family.identity_checks:
                try:
                    result["identity_checks"] = family_evaluation.identity_checks(family, sources,
                                                                                  communities_by_target)
                except family_evaluation.IdentityCheckError as error:
                    identity_error = error
                    result["identity_checks"] = error.table
            if "n_guard" in result:
                try:
                    family_evaluation.check_community_counts(result["n_guard"], name)
                except family_evaluation.CommunityCountError as error:
                    LOGGER.error("%s", error)
                    provenance_writer.write_evaluation_sidecar(
                        sidecar_path, "refused_n_guard", **running, n_guard=error.table.to_dict("records"))
                    return 5
        except evaluation_io.CommunityCoverageError as error:
            LOGGER.error("%s", error)
            provenance_writer.write_evaluation_sidecar(sidecar_path, "refused_community_coverage", **running)
            return 2
        except family_evaluation.SeedSetMismatchError as error:
            LOGGER.error("%s", error)
            provenance_writer.write_evaluation_sidecar(sidecar_path, "refused_seed_set", **running)
            return 4
        fields = family_evaluation.provenance_fields(
            family, sources_used, families_path, argv_record, result["read_log"], result["common_start"],
            communities_by_target)
        fields.update(communities_setting=arguments.communities, inputs=input_hashes,
                      n_guard=result["n_guard"].to_dict("records") if "n_guard" in result else None)
        fields["identity_check_violated"] = identity_error is not None
        if family.outcomes is not None and coverage_rule is not None:
            fields.update(coverage_rule=coverage_rule, coverage_rule_file=str(rule_path),
                          coverage_rule_file_sha256=rule_sha256,
                          band_coverage_handover=handover.get(f"{name}@{arguments.communities}"))
        if strata_record is not None:
            fields["size_strata"] = strata_record
        write_family(out_dir, family, result, fields)
        status_label = "complete" if identity_error is None else "complete_identity_check_violated"
        if result.get("empty"):
            status_label = "complete_nothing_to_score"
        provenance_writer.write_evaluation_sidecar(sidecar_path, status_label, **fields)
        if identity_error is not None:
            LOGGER.error("%s", identity_error)
            status = 3
        elif result.get("empty"):
            LOGGER.error("family %s: no scorable rows or no origin shared by every selector", name)
            status = max(status, 1)
        LOGGER.info("written %s", out_dir)
    return status


if __name__ == "__main__":
    sys.exit(main())
