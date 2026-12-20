"""Read-outs of the tuning pilot from its study records: range-finding edge check, trial budget, thinning comparison.

Range-finding edge check and tree cap, no model is fitted:

    cd <repo> && PYTHONPATH=src python src/scripts/tuning/evaluate_tuning_pilot.py --mode range_finding \
        --tuning_rule config/journal_benchmark/tuning/tuning_rule.yaml \
        --range_finding_dir outputs/tuning/range_finding --arms xgboost,catboost

writes `<range_finding_dir>/report/range_finding_<arm>.json` (per parameter the positions of the best 5 trials in the
(log-)range, edge votes, the tree cap from the staged truncation loss), `range_finding_edge_table.csv` and
`range_finding_provenance.json`. Net arms read their space from
`net_search_spaces` and have no tree cap (`tree_cap: null`).

Thinning comparison, the final incumbents of the three origin variants scored on the hold-out:

    cd <repo> && PYTHONPATH=src python src/scripts/tuning/evaluate_tuning_pilot.py --mode holdout --arms xgboost \
        --pilot_dir outputs/tuning/pilot \
        --thin_all_dir outputs/tuning/pilot_thin_all \
        --thin_last_dir outputs/tuning/pilot_thin_last \
        --thinning_only --output_dir <new directory>

writes `pilot_thinning.csv`, `pilot_thinning_scores.csv` (hold-out MAE of
every variant's final incumbent, 'last' without a decision of its own), `pilot_error_autocorrelation.csv` and the
sidecar. Each study's origins are first checked against its all-origins study; a mismatch stops the run.

The hold-out scoring reads the community series and the weather from the data root: `--data_root`, else
`BENCHMARK_DATA_ROOT`.
"""

import argparse
import hashlib
import json
import logging
import pathlib
import sys

# Before pandas, numpy or torch: the BLAS and OpenMP libraries read their thread count when they load.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.utils.cpu_threads import limit_from_argv, limit_torch

N_THREADS = limit_from_argv(sys.argv)

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rec_forecasting_benchmark.benchmark.tuning import tuning, tuning_pilot
from rec_forecasting_benchmark.benchmark.run.data_loading import set_data_root
from rec_forecasting_benchmark.benchmark.run.grid import ANALYSIS_TIER, load_grid_spec
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.benchmark.tuning.tuning_record import file_sha256
from rec_forecasting_benchmark.benchmark.tuning.tuning_windows import (assert_before, load_rule, load_truncated_inputs,
                                                                       rule_sha256, tuning_end_utc)
from rec_forecasting_benchmark.utils.cli_lists import joined_list

DEFAULT_RULE = "config/journal_benchmark/tuning/tuning_rule.yaml"
DEFAULT_TUNING_ROOT = "outputs/tuning"
MODES = ("range_finding", "holdout")
LOGGER = logging.getLogger("evaluate_tuning_pilot")


def parse_arguments(argv=None):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, required=True,
                        help="range_finding: read-out of the range-finding studies; holdout: hold-out scoring of the "
                             "pilot")
    parser.add_argument("--tuning_rule", default=DEFAULT_RULE, help="tuning rule file")
    parser.add_argument("--range_finding_dir", default=f"{DEFAULT_TUNING_ROOT}/range_finding",
                        help="label directory of the range-finding studies (holds studies/)")
    parser.add_argument("--arms", nargs="+", default=None,
                        help="space or comma separated; default the rule's tuned_arms")
    parser.add_argument("--space_file", action="append", default=[], metavar="ARM=PATH",
                        help="search space file of an arm, overriding the rule (e.g. the version the records ran on)")
    parser.add_argument("--output_dir", default=None, help="default <range_finding_dir>/report, holdout: "
                        "<pilot_dir>/eval")
    parser.add_argument("--pilot_dir", default=f"{DEFAULT_TUNING_ROOT}/pilot",
                        help="holdout: label directory of the pilot studies (holds studies/)")
    parser.add_argument("--thin_all_dir", default=None,
                        help="holdout: label directory of the all-origins studies (e.g. pilot_thin_all); "
                        "enables the thinning comparison")
    parser.add_argument("--thin_last_dir", default=None,
                        help="holdout: label directory of the last-contiguous-origins studies (e.g. "
                        "pilot_thin_last); scored and reported with the thinning comparison, no decision of its own; "
                        "needs --thin_all_dir")
    parser.add_argument("--thinning_only", action="store_true",
                        help="holdout: score only the final incumbent of each pilot study and write the "
                        "thinning-comparison outputs, not the budget read-out")
    parser.add_argument("--communities", nargs="+", default=None,
                        help="space or comma separated, default the rule's pilot communities")
    parser.add_argument("--targets", nargs="+", default=None, help="space or comma separated; default both targets")
    parser.add_argument("--tier", default=None, help="default the rule's selection_tier")
    parser.add_argument("--n_threads", type=int, default=1, help="CPU threads of the numerical libraries")
    parser.add_argument("--device", default=None, help="overrides the arm's device parameter where it has one")
    parser.add_argument("--smoke", action="store_true", help="allow a dirty tree for the origin cache")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; overrides BENCHMARK_DATA_ROOT")
    arguments = parser.parse_args(argv)
    arguments.arms = joined_list(arguments.arms)
    arguments.communities = joined_list(arguments.communities)
    arguments.targets = joined_list(arguments.targets)
    return arguments
def prerun_space_path(rule: dict, arm: str) -> str:
    """Search space file of the arm named by the rule (`net_search_spaces` for net arms)."""
    return rule["net_search_spaces"][arm] if arm in rule.get("tuned_net_arms", []) else rule["search_spaces"][arm]


def run_range_finding(arguments, rule: dict) -> int:
    """Reads the range-finding records of each arm and writes its edge report (`range_finding_<arm>.json`), the edge
    table and the provenance; fits no model. An arm without records is skipped with a message."""
    root = pathlib.Path(arguments.range_finding_dir)
    out_dir = pathlib.Path(arguments.output_dir or root / "report")
    arms = arguments.arms.split(",") if arguments.arms else list(rule["tuned_arms"])
    overrides = dict(item.split("=", 1) for item in arguments.space_file)
    records = tuning_pilot.read_study_records(root / "studies", arms)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = []
    for arm in arms:
        arm_records = [record for record in records if record["arm"] == arm]
        if not arm_records:
            print(f"arm {arm}: no range-finding record under {root / 'studies'}, skipped")
            continue
        space = tuning.load_search_space(overrides.get(arm, prerun_space_path(rule, arm)), "prerun")
        shas = {record["config"]["space_sha256"] for record in arm_records}
        report = tuning_pilot.range_finding_report(records, space, rule, shas, root.name)
        if not report["space_file_matches_records"]:
            LOGGER.warning("%s: the space file differs from the one the records ran on; positions use the file "
                           "(pass --space_file ARM=<version of the records>)", arm)
        (out_dir / f"range_finding_{arm}.json").write_text(json.dumps(report, indent=2) + "\n")
        tables.append(pd.DataFrame(report["per_unit_parameters"]))
        widen = {item["parameter"]: item["widen"] for item in report["per_parameter"] if item["widen"]}
        devices = sorted({unit["device"] for unit in report["units"]})
        cap = report["tree_cap"]
        cap_text = "no tree count" if cap is None else f"tree cap {cap['cap']} (worst loss per cap {cap['worst_loss_per_cap']})"
        print(f"arm {arm}: {len(report['units'])} units, devices {devices}, widen {widen or 'none'}, {cap_text}")
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(out_dir / "range_finding_edge_table.csv", index=False)
    write_sidecar(out_dir / "range_finding_provenance.json", device=None, model_class=None, seed=None,
                  rule=str(arguments.tuning_rule), source_dir=str(root), arms=arms)
    return 0


class PilotScorer:
    """Scores study records on the pilot hold-out; inputs, context and hold-out are built once per (community, target,
    arm)"""

    def __init__(self, arguments, rule: dict):
        self.arguments, self.rule = arguments, rule
        self.spec = load_grid_spec(rule["grid"])
        self.tier = arguments.tier or rule["selection_tier"]
        self.out_dir = pathlib.Path(arguments.output_dir or pathlib.Path(arguments.pilot_dir) / "eval")
        self.inputs, self.units = {}, {}

    def unit(self, community_id: int, target: str, arm: str) -> dict:
        """Base config, cell context, hold-out origins, split and origin cache of one (community, target, arm), built
        on first use from the inputs truncated at the rule's tuning end."""
        key = (community_id, target, arm)
        if key not in self.units:
            if community_id not in self.inputs:
                cut = tuning_end_utc(self.rule["tuning_end_local"], self.rule["timezone"])
                loaded = load_truncated_inputs(community_id, self.spec, cut, with_forecast=self.tier != ANALYSIS_TIER)
                assert_before(loaded, cut)
                self.inputs[community_id] = loaded
            inputs = self.inputs[community_id]
            base_config = tuning.arm_config(self.spec, arm, target)
            context = tuning.base_context(community_id, target, arm, self.rule, self.spec, inputs, self.tier,
                                          self.arguments.n_threads, self.arguments.device, base_config)
            holdout, split = tuning_pilot.pilot_holdout_origins(context, self.rule)
            cache = tuning.open_origin_cache(self.out_dir / "cache" / f"community{community_id}_{target}_{arm}",
                                             tuning.canonical_sha256(inputs.input_sha256), self.arguments.smoke)
            self.units[key] = dict(base_config=base_config, context=context, holdout=holdout, split=split,
                                   cache=cache)
        return self.units[key]

    def score(self, record: dict, checkpoints, variant: str):
        """Hold-out scores of the record's incumbents at `checkpoints` (with `variant` as first column) and the
        per-origin errors of each candidate."""
        unit = self.unit(record["community_id"], record["target"], record["arm"])
        space = tuning.load_search_space(prerun_space_path(self.rule, record["arm"]), record["config"]["space_section"])
        if space.space_sha256 != record["config"]["space_sha256"]:
            LOGGER.warning("%s: the search space file differs from the one the study ran on", record["study_name"])
        incumbents = tuning_pilot.incumbent_trajectory(record, checkpoints)
        evaluate = tuning_pilot.make_evaluator(record, space, unit["base_config"], unit["context"], self.spec,
                                               unit["cache"], unit["holdout"])
        scores, per_origin = tuning_pilot.score_on_holdout(record, incumbents, evaluate, unit["holdout"],
                                                           split=unit["split"])
        scores.insert(0, "variant", variant)
        scores["space_file_matches_record"] = space.space_sha256 == record["config"]["space_sha256"]
        return scores, per_origin


def score_records(scorer: PilotScorer, records: list, checkpoints, variant: str, skipped: list):
    """Scores every record; a refused hold-out is appended to `skipped`. Returns the score tables, the per-origin
    errors of the checkpoint incumbents and those of the final incumbents."""
    tables, errors, last_errors = [], {}, {}
    for record in records:
        try:
            scores, per_origin = scorer.score(record, checkpoints, variant)
        except tuning_pilot.HoldoutRefused as error:
            skipped.append(dict(study=record["study_name"], variant=variant, reason=str(error), arm=record["arm"],
                                community_id=record["community_id"], target=record["target"]))
            LOGGER.error("%s skipped: %s", record["study_name"], error)
            continue
        tables.append(scores)
        for row in scores.itertuples():
            series = per_origin[row.candidate]
            community_arm_target = (record["community_id"], record["arm"], record["target"])
            if row.is_last:
                last_errors[(*community_arm_target, variant, record["replicate"])] = series
            else:
                errors[(*community_arm_target, record["replicate"], row.checkpoint)] = series
    return tables, errors, last_errors


def checkpoints_for_arms(rule: dict, arms: list[str]) -> list[int]:
    """The rule's checkpoints; a net pilot ran `search.net_pilot_trials` trials, so its checkpoints stop there and an
    unconverged net unit reads T = that cap, not the tree cap. Trees and nets are read out in separate runs."""
    checkpoints = [int(t) for t in rule["pilot"]["checkpoints"]]
    nets = set(rule.get("tuned_net_arms", []))
    if not set(arms) & nets:
        return checkpoints
    if not set(arms) <= nets:
        raise SystemExit(f"--arms {arms} mixes tree and net arms: their pilots ran different trial counts, read them "
                         "out separately")
    cap = int(rule["search"]["net_pilot_trials"])
    return [t for t in checkpoints if t <= cap]


def holdout_errors_frame(errors: dict, thin_errors: dict) -> pd.DataFrame:
    """The per-origin hold-out errors behind every SE: `errors` (budget, spread variant, per checkpoint) and
    `thin_errors` (thinning, final incumbent of each variant, checkpoint NA)"""
    parts = [(*key[:3], "spread", key[3], key[4], series) for key, series in errors.items()]
    parts += [(*key[:3], key[3], key[4], pd.NA, series) for key, series in thin_errors.items()]
    frames = [pd.DataFrame(dict(community_id=community_id, arm=arm, target=target, variant=variant, replicate=replicate,
                                checkpoint=checkpoint, origin=series.index.tz_convert("UTC"),
                                error=series.to_numpy(float)))
              for community_id, arm, target, variant, replicate, checkpoint, series in parts]
    frame = pd.concat(frames, ignore_index=True)
    frame["checkpoint"] = frame["checkpoint"].astype("Int64")
    return frame


def write_holdout_errors(path: pathlib.Path, frame: pd.DataFrame, state: dict) -> str:
    """Parquet with the code state in its schema metadata; returns the file's sha256 for the sidecar"""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table.replace_schema_metadata({**(table.schema.metadata or {}), b"code": json.dumps(state).encode()}),
                   path, compression="zstd")
    return file_sha256(path)


def record_shas(directories: dict) -> dict:
    """One hash over the sorted sha256 of every study file of each label directory"""
    result = {}
    for label, directory in directories.items():
        shas = sorted(file_sha256(path) for path in pathlib.Path(directory, "studies").glob("study_*.json"))
        result[label] = dict(n_records=len(shas), sha256=hashlib.sha256("\n".join(shas).encode()).hexdigest())
    return result


def run_holdout(arguments, rule: dict) -> int:
    """Scores the pilot studies on the hold-out and writes the budget read-out (curves, checkpoint and selection
    spread, budget steps, `pilot_budget.json`; not with `--thinning_only`) and, with `--thin_all_dir`, the thinning
    comparison, plus the per-origin errors and the provenance. Exits when `--thin_last_dir` or `--thinning_only` comes
    without `--thin_all_dir`, when no record can be scored or when the origin variants do not match; returns 1 when an
    arm has no unit with a budget step."""
    pilot = rule["pilot"]
    arms = arguments.arms.split(",") if arguments.arms else list(rule["tuned_arms"])
    checkpoints = checkpoints_for_arms(rule, arms)
    community_ids = ({int(community) for community in arguments.communities.split(",")}
                     if arguments.communities else set(pilot["communities"]))
    targets = set(arguments.targets.split(",")) if arguments.targets else {"consumption", "generation"}

    def wanted(records):
        return [r for r in records if r["community_id"] in community_ids and r["target"] in targets]

    scorer = PilotScorer(arguments, rule)
    out_dir = scorer.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    limit_torch(arguments.n_threads)
    skipped = []
    if (arguments.thin_last_dir or arguments.thinning_only) and not arguments.thin_all_dir:
        raise SystemExit("--thin_last_dir and --thinning_only need --thin_all_dir "
                         "(the reference of the thinning comparison)")
    pilot_records = wanted(tuning_pilot.read_study_records(pathlib.Path(arguments.pilot_dir) / "studies", arms))
    variant_records = {}
    if arguments.thin_all_dir:
        variant_records["all"] = wanted(tuning_pilot.read_study_records(
            pathlib.Path(arguments.thin_all_dir) / "studies", arms))
        mismatches = tuning_pilot.check_variant_origins(variant_records["all"], pilot_records, "spread")
        if arguments.thin_last_dir:
            variant_records["last"] = wanted(tuning_pilot.read_study_records(
                pathlib.Path(arguments.thin_last_dir) / "studies", arms))
            mismatches += tuning_pilot.check_variant_origins(variant_records["all"], variant_records["last"], "last")
        if mismatches:
            pd.DataFrame(mismatches).to_csv(out_dir / "pilot_thinning_origin_mismatches.csv", index=False)
            raise SystemExit(f"{len(mismatches)} studies do not match their origin variant, see "
                             "pilot_thinning_origin_mismatches.csv")
    arm_points = {} if arguments.thinning_only else tuning_pilot.arm_checkpoints(pilot_records, checkpoints)
    pilot_checkpoints = [] if arguments.thinning_only else checkpoints
    tables, errors, last_errors = score_records(scorer, pilot_records, pilot_checkpoints, "spread", skipped)
    if not tables:
        pd.DataFrame(skipped).to_csv(out_dir / "pilot_skipped.csv", index=False)
        raise SystemExit("no pilot record could be scored, see pilot_skipped.csv")
    table = tuning_pilot.overtuning_table(pd.concat(tables, ignore_index=True))
    budget, thin_errors = {}, {}
    if not arguments.thinning_only:
        table.to_csv(out_dir / "pilot_holdout_curves.csv", index=False)
        tuning_pilot.checkpoint_spread(table).to_csv(out_dir / "pilot_checkpoint_spread.csv", index=False)
        tuning_pilot.selection_spread(table).to_csv(out_dir / "pilot_selection_spread.csv", index=False)
        steps = tuning_pilot.budget_steps(errors, arm_points, int(pilot["bootstrap_block_days"]),
                                          int(pilot["n_boot"]), int(pilot["boot_seed"]), int(pilot["replicates"]))
        steps.to_csv(out_dir / "pilot_budget_steps.csv", index=False)
        budget = tuning_pilot.fixed_budget(steps, arm_points) if len(steps) else {}

    if arguments.thin_all_dir:
        variant_tables, thin_errors = list(tables), dict(last_errors)
        for variant, records in variant_records.items():
            scored, _, variant_errors = score_records(scorer, records, [], variant, skipped)
            variant_tables += scored
            thin_errors.update(variant_errors)
        variant_scores = tuning_pilot.thinning_variant_scores(variant_tables)
        variant_scores.to_csv(out_dir / "pilot_thinning_scores.csv", index=False)
        decision_errors = {k: v for k, v in thin_errors.items() if k[3] in ("spread", "all")}
        thinning = tuning_pilot.thinning_comparison(
            decision_errors, float(pilot["thinning_margin"]), float(pilot["max_paired_se"]),
            int(pilot["bootstrap_block_days"]), int(pilot["n_boot"]), int(pilot["boot_seed"]))
        thinning.to_csv(out_dir / "pilot_thinning.csv", index=False)
        skipped.extend(thinning.attrs.get("skipped_units", []))
        autocorrelation = [dict(community_id=k[0], arm=k[1], target=k[2], variant=k[3], replicate=k[4],
                                **{f"lag{lag}": value
                                   for lag, value in tuning_pilot.error_autocorrelation(series).items()})
                           for k, series in thin_errors.items()]
        pd.DataFrame(autocorrelation).to_csv(out_dir / "pilot_error_autocorrelation.csv", index=False)
        table = pd.concat([table, variant_scores], ignore_index=True)
        for row in variant_scores[~variant_scores["space_file_matches_record"].astype(bool)].itertuples():
            LOGGER.warning("community %s %s %s %s r%s: the search space file differs from the one the study ran on",
                           row.community_id, row.arm, row.target, row.variant, row.replicate)
    pd.DataFrame(skipped, columns=["study", "variant", "reason"]).to_csv(out_dir / "pilot_skipped.csv", index=False)
    skipped_units = list(skipped)
    exit_code = 0
    if not arguments.thinning_only:
        expected = [(community_id, target, arm) for community_id in sorted(community_ids) for target in sorted(targets)
                    for arm in arms]
        skipped_units += tuning_pilot.missing_units(
            budget, expected, {(r["community_id"], r["target"], r["arm"]) for r in pilot_records})
        tuning_pilot.mark_incomplete(budget, skipped_units)
        (out_dir / "pilot_budget.json").write_text(
            json.dumps({**budget, "skipped_units": skipped_units}, indent=2, default=int) + "\n")
        empty_arms = [arm for arm in arms if arm not in budget]
        if empty_arms:
            LOGGER.error("arm(s) %s have no unit with a budget step, see skipped_units in pilot_budget.json",
                         empty_arms)
            exit_code = 1
    errors_file = None
    if errors or thin_errors:
        state = tuning.current_code_state()
        errors_file = dict(file="pilot_holdout_errors.parquet", sha256=write_holdout_errors(
            out_dir / "pilot_holdout_errors.parquet", holdout_errors_frame(errors, thin_errors), state))
    provenance = {**tuning.current_code_state(), **dict(
        device=sorted(set(",".join(table["device"]).split(","))),
        model_class=sorted(set(",".join(table["model_class"]).split(","))), seed=int(pilot["boot_seed"]),
        rule=str(arguments.tuning_rule), rule_sha256=rule_sha256(arguments.tuning_rule),
        search_space_sha256={arm: file_sha256(prerun_space_path(rule, arm)) for arm in sorted(set(table["arm"]))},
        record_sha256=record_shas({label: directory for label, directory in
                                   (("pilot", arguments.pilot_dir), ("thin_all", arguments.thin_all_dir),
                                    ("thin_last", arguments.thin_last_dir)) if directory}),
        holdout_errors=errors_file, pilot_dir=str(arguments.pilot_dir), thin_all_dir=arguments.thin_all_dir,
        thin_last_dir=arguments.thin_last_dir, thinning_only=bool(arguments.thinning_only),
        tier=scorer.tier, checkpoints=pilot_checkpoints, arm_checkpoints=arm_points,
        n_skipped=len(skipped), n_skipped_units=len(skipped_units))}
    (out_dir / "pilot_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for (arm, device), group in table.groupby(["arm", "device"]):
        print(f"arm {arm}: device {device}, failed share on the hold-out max {group['failed_share'].max():.4f}, "
              f"T {budget.get(arm, {}).get('T')} not_converged {budget.get(arm, {}).get('not_converged')}")
    print(f"{len(skipped)} records skipped; outputs in {out_dir}")
    return exit_code


def main(argv=None) -> int:
    """Runs the selected read-out."""
    arguments = parse_arguments(argv)
    if arguments.data_root:
        set_data_root(arguments.data_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rule = load_rule(arguments.tuning_rule)
    if arguments.mode == "holdout":
        return run_holdout(arguments, rule)
    return run_range_finding(arguments, rule)


if __name__ == "__main__":
    sys.exit(main())
