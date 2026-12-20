"""Check cells and the transfer evaluation of one tuned arm and target.

    cd <repo> && PYTHONPATH=src python src/scripts/tuning/evaluate_tuning_transfer.py --mode check_cells \
        --tuning_rule <the arm's tagged rule file> --arm xgboost --target consumption --stage hp \
        --tuning_dir outputs/tuning/<label> --tiers analysis,aifs --n_threads 2
    ... --mode transfer --tuning_rule <rule> --arm xgboost --target consumption --tuning_dir <dir>

`--mode check_cells` fits the default and every tuning community's parameters of `--stage` on every check block of
every tuning community (or of `--community`, which must be one of them) and writes one cell each under
`<tuning_dir>/check_cells/<arm>_<target>_<stage>/block<b>/`; a rerun skips the cells whose spec hash is on disk.
The aifs tier runs only on blocks that start at or after the rule's `aifs_first_origin`.
`--mode transfer` fits nothing: it reads the study records and the check cells, refuses a missing record or cell,
study records with more than one `rule_sha256` and one that differs from the sha256 of `--tuning_rule`, and writes
`<tuning_dir>/transfer_record_<arm>_<target>.json` and `<tuning_dir>/transfer_eval/<arm>_<target>/{loco_readout.csv,
ratio_matrix.csv, evaluation_provenance.json}`. The donor and the labels come from the selection tier only;
`--tiers` adds diagnostic tiers to the ratio matrices.
Supported arms: tuned tree arms (`tuned_arms` of the rule) and tuned net arms (`tuned_net_arms`) whose rule carries
a `net_transfer` entry; a net arm without it is refused. A net arm runs `--stage hp` only (no fs check cells), its
transfer reads hp records and cells only and its record carries `arm_kind: "net"`, no fs entry and no fs label.
Reads local files only. Both modes read the community series of the data root (`--mode check_cells` also its
weather), set by `--data_root`, else `BENCHMARK_DATA_ROOT`.
"""

import argparse
import logging
import pathlib
import sys

import yaml

# Before pandas, numpy or torch: the BLAS and OpenMP libraries read their thread count when they load.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.utils.cpu_threads import limit_from_argv, limit_torch

N_THREADS = limit_from_argv(sys.argv)

from rec_forecasting_benchmark.benchmark.run import provenance_writer
from rec_forecasting_benchmark.benchmark.tuning import tuning, tuning_transfer, tuning_windows
from rec_forecasting_benchmark.benchmark.run.data_loading import set_data_root
from rec_forecasting_benchmark.benchmark.run.grid import ANALYSIS_TIER, load_grid_spec
from rec_forecasting_benchmark.utils.cli_lists import joined_list

LOGGER = logging.getLogger("evaluate_tuning_transfer")
MODES = ("check_cells", "transfer")
TRANSFER_EVAL_DIRECTORY = "transfer_eval"


def parse_arguments(argv=None):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, required=True,
                        help="check_cells: one community's check cells; transfer: the transfer evaluation of the arm")
    parser.add_argument("--tuning_rule", required=True, help="the rule file the arm's study records are tagged with")
    parser.add_argument("--arm", required=True, help="tuned arm")
    parser.add_argument("--target", choices=tuning_transfer.TARGETS, required=True, help="target of the tuned arm")
    parser.add_argument("--tuning_dir", required=True, help="label directory of the studies, <tuning_root>/<label> of "
                                                            "run_tuning_study.py "
                             "(for example outputs/tuning/main): studies/, check_cells/, outputs")
    parser.add_argument("--stage", choices=tuning_transfer.STAGES, help="--mode check_cells only")
    parser.add_argument("--tiers", nargs="+", default=ANALYSIS_TIER,
                        help="space or comma separated; the selection tier is required")
    parser.add_argument("--community", type=int, help="--mode check_cells only: one tuning community")
    parser.add_argument("--n_threads", type=int, default=1, help="--mode check_cells only")
    parser.add_argument("--device", default=None, help="--mode check_cells only")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; overrides BENCHMARK_DATA_ROOT")
    arguments = parser.parse_args(argv)
    arguments.tiers = joined_list(arguments.tiers)
    return arguments
def validate_arguments(arguments, rule: dict) -> None:
    """Exits when the arm cannot be transferred, `--community` is no tuning community, or the mode-specific flags do
    not fit (`--stage` required for check cells, fs refused for a net arm; no `--stage`/`--community` for transfer)."""
    try:
        tuning_transfer.assert_transfer_arm(rule, arguments.arm)
        if arguments.community is not None:
            tuning_transfer.assert_tuning_community(rule, arguments.target, arguments.community)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if arguments.mode == "check_cells":
        if arguments.stage is None:
            raise SystemExit("--mode check_cells needs --stage fs|hp")
        if arguments.stage not in tuning_transfer.transfer_stages_of(rule, arguments.arm):
            raise SystemExit(f"{arguments.arm!r} is a tuned net arm: no feature step, no fs check cells, only "
                             "--stage hp")
    elif arguments.stage is not None or arguments.community is not None:
        raise SystemExit("--stage and --community belong to --mode check_cells; --mode transfer reads every stage "
                         "and every tuning community")


def default_resolved_of(spec: dict, arm: str, target: str) -> dict:
    """The default configuration of the arm: the arm config's features and no parameter override."""
    return dict(x_features=list(tuning.arm_config(spec, arm, target)["x_features"]), model_params={},
                source="default")


def expected_device_of(rule: dict, arm: str) -> str:
    """`expected_device` of the arm's search space file; raises ValueError when it is missing."""
    net = arm in rule.get("tuned_net_arms", [])
    with open(rule["net_search_spaces" if net else "search_spaces"][arm], encoding="utf-8") as handle:
        device = yaml.safe_load(handle).get("expected_device")
    if not isinstance(device, str) or not device:
        raise ValueError(f"the search space of {arm} has no expected_device")
    return device


def run_check_cells_mode(arguments, rule: dict, rule_sha256: str, spec: dict) -> int:
    """Fits and writes the check cells of one stage; refuses a dirty tree (the cells carry the commit)."""
    study = tuning_transfer.read_study_records(arguments.tuning_dir, rule, arguments.arm, arguments.target,
                                               rule_sha256)
    communities = rule["tuning_communities"][arguments.target]
    hourly_by_community = {community: tuning_transfer.truncated_hourly(community, rule) for community in communities}
    tuning_transfer.check_records_against_blocks(
        study["records"], rule, tuning_transfer.first_origins_of(hourly_by_community, rule, spec))
    dirty = tuning.current_code_state()["git_dirty"]
    if dirty is not False:
        raise SystemExit(f"--mode check_cells refuses a tree that is not clean (git_dirty={dirty}): the cells carry "
                         "the commit as their identity")
    if arguments.arm in rule.get("tuned_net_arms", []):
        limit_torch(arguments.n_threads)
    runner = tuning_transfer.CheckCellRunner(spec, rule, arguments.n_threads, arguments.device)
    summaries = tuning_transfer.run_check_cells(
        rule, arguments.arm, arguments.target, arguments.stage, study["records"],
        pathlib.Path(arguments.tuning_dir) / tuning_transfer.CHECK_CELLS_DIRECTORY, arguments.tiers.split(","),
        rule_sha256=rule_sha256, record_shas=study["record_shas"], runner=runner,
        default_resolved=default_resolved_of(spec, arguments.arm, arguments.target),
        community_ids=None if arguments.community is None else [arguments.community])
    for summary in summaries:
        if summary["status"] == "written":
            share = (summary["n_failed_origins"] or 0) / max(summary["n_origins_scored"] or 0, 1)
            print(f"{summary['cell_id']} block {summary['check_block']}: written, failed share {share:.4f}, "
                  f"device {summary['device']}")
        else:
            print(f"{summary['cell_id']} block {summary['check_block']}: {summary['status']}")
    print(f"{len(summaries)} check cells, {sum(s['status'] == 'written' for s in summaries)} written")
    return 0


def run_transfer_mode(arguments, rule: dict, rule_sha256: str, spec: dict) -> int:
    """Evaluates the transfer from the records and check cells and writes the transfer record, the ratio matrix,
    `loco_readout.csv` and the provenance; fits nothing."""
    tuning_transfer.read_study_records(arguments.tuning_dir, rule, arguments.arm, arguments.target, rule_sha256)
    code = provenance_writer.code_state()
    tiers = arguments.tiers.split(",")
    evaluation = tuning_transfer.evaluate_transfer(
        rule, arguments.arm, arguments.target, arguments.tuning_dir, rule_sha256, spec,
        default_resolved_of(spec, arguments.arm, arguments.target), code, tiers,
        expected_device=expected_device_of(rule, arguments.arm))
    stem = f"{arguments.arm}_{arguments.target}"
    out_dir = pathlib.Path(arguments.tuning_dir) / TRANSFER_EVAL_DIRECTORY / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ratio_matrix.csv").write_bytes(evaluation["ratio_matrix_csv"].encode())
    evaluation["loco_frame"].to_csv(out_dir / "loco_readout.csv", index=False)
    record_path = pathlib.Path(arguments.tuning_dir) / f"transfer_record_{stem}.json"
    record = tuning_transfer.write_transfer_record(record_path, evaluation["record"])
    provenance_writer.write_sidecar(
        out_dir / "evaluation_provenance.json", mode="transfer", rule=str(arguments.tuning_rule),
        rule_sha256=rule_sha256,
        arm=arguments.arm, target=arguments.target, tiers=tiers, selection_tier=rule["selection_tier"],
        tuning_dir=str(arguments.tuning_dir), n_study_records=len(record["study_records"]),
        n_check_cells=evaluation["n_check_cells"], atypical_defined=evaluation["atypical_defined"],
        ratio_matrix_csv_sha256=record["ratio_matrix_csv_sha256"], transfer_record=str(record_path),
        donor=record["donor"], label=record["label"],
        **({"arm_kind": record["arm_kind"]} if "arm_kind" in record else {}))
    print(f"transfer record {record_path}: donor {record['donor']}, labels {record['label']}, "
          f"{evaluation['n_check_cells']} check cells, atypical split "
          f"{'on' if evaluation['atypical_defined'] else 'off (rule defines no strata.atypical_profile)'}")
    return 0


def main(argv=None) -> int:
    """Runs the selected mode; a ValueError or FileNotFoundError exits with its message."""
    arguments = parse_arguments(argv)
    if arguments.data_root:
        set_data_root(arguments.data_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rule = tuning_windows.load_rule(arguments.tuning_rule)
    validate_arguments(arguments, rule)
    rule_sha256 = tuning_windows.rule_sha256(arguments.tuning_rule)
    spec = load_grid_spec(rule["grid"])
    try:
        if arguments.mode == "check_cells":
            return run_check_cells_mode(arguments, rule, rule_sha256, spec)
        return run_transfer_mode(arguments, rule, rule_sha256, spec)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error


if __name__ == "__main__":
    sys.exit(main())
