"""Runs one tuning study, the library-default rows, or the default-identity check.

    cd <repo> && PYTHONPATH=src python src/scripts/tuning/run_tuning_study.py --mode study \
        --arm xgboost --target consumption --community 2 --stage fs --label <label> --n_threads 2

`--mode study`: `--label` is required and must agree with the pilot and range-finding flags (`LABEL_REQUIREMENTS`); B,
the number of check blocks, is the rule's `check_blocks.selected_b` and has no command-line twin. Besides the flag
table the rule bounds the tier, the community set, `--n_trials` and the pilot's replicates per label. `--n_threads` is
required. Without `--smoke` the rule and the search space must be tracked by git and unchanged (no ignored draft), the
working tree must be clean and HEAD must carry a git tag (`git describe --exact-match --tags HEAD`).
One Optuna study (community x arm x target x stage) in `<output_dir>/journals/<study>.journal`, the
origin cache in `<output_dir>/cache/<study>/`, the record in `<output_dir>/studies/study_<study>.json`. The hp stage
fixes the features of the community's fs record (`--fs_record`) or, for the pilot, range-finding and every study of a
net arm (no feature step), the arm config's own (`--fixed_features control`). A rerun resumes; a study never
restarts from scratch and never resumes under another commit.
`--mode default_rows`: the library-default row of one (`--community`, `--target`, `--arm`) per tier.
`--mode default_identity`: bit-identity of the default rows against the in-window cells of the grid (exit 1 if not).
SIGUSR1 stops a study between origins: the finished origins are already on disk, `STUDY_INCOMPLETE <study>` is
printed and the exit code is 0; rerunning the same command resumes the study.

The community series and the weather are read from the data root: `--data_root`, else `BENCHMARK_DATA_ROOT`.
"""

import argparse
import logging
import pathlib
import sys

# Before pandas, numpy or torch: the BLAS and OpenMP libraries read their thread count when they load.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.utils.cpu_threads import limit_from_argv, limit_torch

N_THREADS = limit_from_argv(sys.argv)

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import scoring_io
from rec_forecasting_benchmark.benchmark.tuning import tuning
from rec_forecasting_benchmark.benchmark.run.data_loading import set_data_root
from rec_forecasting_benchmark.benchmark.run.grid import ANALYSIS_TIER, load_grid_spec
from rec_forecasting_benchmark.benchmark.tuning.tuning_record import file_sha256, read_tuning_record, study_name
from rec_forecasting_benchmark.benchmark.tuning.tuning_windows import (
    assert_before,
    assert_tuning_community,
    load_rule,
    load_truncated_inputs,
    rule_sha256,
    tuning_end_utc,
)
from rec_forecasting_benchmark.utils.cli_lists import joined_list

LOGGER = logging.getLogger("run_tuning_study")
DEFAULT_RULE = "config/journal_benchmark/tuning/tuning_rule.yaml"
DEFAULT_TUNING_ROOT = "outputs/tuning"
MODES = ("study", "default_rows", "default_identity")
SMOKE_PREFIX = "smoke"
CONTROL = "control"
RULE_LABEL = "run_label"
PILOT_REQUIREMENTS = dict(stage=tuning.HP_STAGE, range_finding=False, holdout_split=True, fixed_features=CONTROL,
                          space_section="final", origin_variant="spread", n_search_origins=None)
LABEL_REQUIREMENTS = {
    "range_finding": dict(PILOT_REQUIREMENTS, range_finding=True, space_section="prerun", replicate=1),
    "pilot": dict(PILOT_REQUIREMENTS),
    "pilot_thin_all": dict(PILOT_REQUIREMENTS, origin_variant="all"),
    "pilot_thin_last": dict(PILOT_REQUIREMENTS, origin_variant="last"),
    RULE_LABEL: dict(range_finding=False, holdout_split=False, fixed_features=None, space_section="final",
                     n_search_origins=None, replicate=1),
}


def parse_arguments(argv=None):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, default="study",
                        help="study: one Optuna study; default_rows: library-default rows; default_identity: check "
                             "against the grid")
    parser.add_argument("--tuning_rule", default=DEFAULT_RULE, help="tuning rule file")
    parser.add_argument("--label", default=None, help="study label directory under --tuning_root; required for "
                        "--mode study, there is no default; a smoke run needs a label starting with 'smoke'")
    parser.add_argument("--tuning_root", default=DEFAULT_TUNING_ROOT,
                        help="root of the tuning outputs; a study writes to <tuning_root>/<label>/")
    parser.add_argument("--output_dir", default=None, help="overrides <tuning_root>/<label>")
    parser.add_argument("--arm", help="arm to tune")
    parser.add_argument("--target", choices=("consumption", "generation"), help="target of the study")
    parser.add_argument("--community", type=int, help="community id of the study")
    parser.add_argument("--stage", choices=(tuning.FS_STAGE, tuning.HP_STAGE),
                        help="fs: feature selection; hp: hyperparameters")
    parser.add_argument("--fs_record", default=None, help="the community's fs record; --stage hp needs it or "
                        "--fixed_features control")
    parser.add_argument("--fixed_features", choices=(CONTROL,), default=None,
                        help="hp stage: keep the features of the arm config")
    parser.add_argument("--n_trials", type=int, default=None, help="fs: defaults to 2 ** pool size")
    parser.add_argument("--n_search_origins", type=int, default=None,
                        help="number of search origins; default the rule's search.n_search_origins "
                        "(range-finding: range_finding.n_search_origins)")
    parser.add_argument("--replicate", type=int, default=1, help="replicate number; enters the sampler seed")
    parser.add_argument("--space_section", choices=("prerun", "final"), default="final",
                        help="section of the search space file")
    parser.add_argument("--range_finding", action="store_true",
                        help="range-finding study (wide search space, label requirements of range finding)")
    parser.add_argument("--holdout_split", action="store_true", help="pilot: search origins without the hold-out")
    parser.add_argument("--origin_variant", choices=tuning.ORIGIN_VARIANTS, default="spread",
                        help="search origins: spread over the window, all admitted, or the last ones")
    parser.add_argument("--smoke", action="store_true", help="allows an untagged or dirty tree; label 'smoke*'")
    parser.add_argument("--tier", default=None, help="default is the rule's selection_tier")
    parser.add_argument("--n_threads", type=int, required=True, help="CPU threads of the numerical libraries")
    parser.add_argument("--device", default=None, help="overrides the arm's device parameter where it has one")
    parser.add_argument("--tiers", nargs="+", default=ANALYSIS_TIER, help="default_rows and default_identity: comma "
                                                                          "separated")
    parser.add_argument("--predictions_dir", default=None,
                        help="default_identity: predictions root with one grid-hash directory, or that grid-hash "
                             "directory (as for the scoring entry points)")
    parser.add_argument("--date_range", default=None, help="default_identity: first,last origin day (local dates, both "
                                                           "inclusive)")
    parser.add_argument("--communities", nargs="+", default=None, help="default_identity: community ids")
    parser.add_argument("--arms", nargs="+", default=None, help="default_identity: arms")
    parser.add_argument("--targets", nargs="+", default=None, help="default_identity: targets")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; overrides BENCHMARK_DATA_ROOT")
    arguments = parser.parse_args(argv)
    arguments.tiers = joined_list(arguments.tiers)
    arguments.communities = joined_list(arguments.communities)
    arguments.arms = joined_list(arguments.arms)
    arguments.targets = joined_list(arguments.targets)
    return arguments
def label_of(arguments) -> str:
    """`--label`; exits when it is missing."""
    if not arguments.label:
        raise SystemExit("--mode study needs --label (no default: the label decides which directory and which "
                         "study a run belongs to)")
    return arguments.label


def selected_b_of(rule: dict) -> int:
    """The rule's `check_blocks.selected_b`; exits when it is null or not a key of `b_assignment`."""
    check_blocks = rule["check_blocks"]
    selected = check_blocks.get("selected_b")
    if selected is None:
        raise SystemExit("the rule's check_blocks.selected_b is null or missing: choose B and write it into "
                         "the rule before any study runs")
    if selected not in check_blocks["b_assignment"]:
        raise SystemExit(f"check_blocks.selected_b {selected!r} is not a key of b_assignment "
                         f"{sorted(check_blocks['b_assignment'])}")
    return selected


def rule_entry(rule: dict, section: str, key: str):
    """`rule[section][key]`; exits when it is missing."""
    entry = rule.get(section, {}).get(key)
    if entry is None:
        raise SystemExit(f"the rule lacks {section}.{key}, which the label checks need")
    return entry


def label_bounds_violations(arguments, rule: dict, key: str) -> list[str]:
    """What the rule bounds besides the flag table: the tier, the community set, the trial count, the replicates"""
    violations = []
    if arguments.tier not in (None, rule["selection_tier"]):
        violations.append(f"--tier must be the rule's selection_tier {rule['selection_tier']!r} "
                          f"(got {arguments.tier!r})")
    section = "range_finding" if key == "range_finding" else "pilot" if key.startswith("pilot") else None
    if section is not None:
        communities = rule_entry(rule, section, "communities")
        if arguments.community not in communities:
            violations.append(f"community {arguments.community} is not in the rule's {section}.communities "
                              f"{communities}")
    limit_section, limit_key = ("range_finding", "max_trials") if key == "range_finding" else ("search", "trial_cap")
    max_trials = rule_entry(rule, limit_section, limit_key)
    if arguments.n_trials is not None and arguments.n_trials > max_trials:
        violations.append(f"--n_trials must be at most {max_trials} (got {arguments.n_trials})")
    if section == "pilot":
        replicates = rule_entry(rule, "pilot", "replicates")
        if not 1 <= arguments.replicate <= replicates:
            violations.append(f"--replicate must be between 1 and the rule's pilot.replicates {replicates} "
                              f"(got {arguments.replicate})")
    return violations


def validate_label_consistency(arguments, rule: dict) -> None:
    """Exits unless the flags match the requirements of the label (`LABEL_REQUIREMENTS`; the rule's run label for the
    final studies) and the rule's bounds; a `smoke*` label is not checked."""
    label = label_of(arguments)
    if label.startswith(SMOKE_PREFIX):
        return
    key = RULE_LABEL if label == rule["run_label"] else label
    requirements = LABEL_REQUIREMENTS.get(key)
    if requirements is None:
        known = sorted(set(LABEL_REQUIREMENTS) - {RULE_LABEL})
        raise SystemExit(f"--label {label!r} is neither the rule's run_label {rule['run_label']!r}, one of {known} "
                         f"nor a '{SMOKE_PREFIX}*' label")
    if key == RULE_LABEL and arguments.arm in rule.get("tuned_net_arms", []):
        # a net arm has no feature step (no fs record), so its final hp study runs at the arm config's own features
        requirements = dict(requirements, fixed_features=CONTROL)
    violations = []
    for name, required in requirements.items():
        value = getattr(arguments, name)
        if value != required:
            violations.append(f"--{name} must be {'off' if required in (False, None) else repr(required)} "
                              f"(got {value!r})")
    violations += label_bounds_violations(arguments, rule, key)
    if violations:
        raise SystemExit(f"label {label!r}: " + "; ".join(violations))


def out_dir_of(arguments) -> pathlib.Path:
    """`--output_dir`, else `<tuning_root>/<label>`."""
    return pathlib.Path(arguments.output_dir or pathlib.Path(arguments.tuning_root) / label_of(arguments))


def validate_study_arguments(arguments, rule: dict) -> None:
    """Exits on an inconsistent `--mode study` call: missing study keys, an arm or community the rule does not tune,
    an fs stage of a net arm, `--smoke` without a `smoke*` label (or the reverse), a label mismatch, or stage flags
    that do not go together (fs: no `--fs_record`/`--fixed_features`; hp: exactly one of them and `--n_trials`)."""
    missing = [name for name in ("label", "arm", "target", "community", "stage")
               if getattr(arguments, name) in (None, "")]
    if missing:
        raise SystemExit(f"--mode study needs --{', --'.join(missing)}")
    try:
        tuning.assert_tuned_arm(rule, arguments.arm)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if arguments.arm in rule.get("tuned_net_arms", []):
        if arguments.stage == tuning.FS_STAGE:
            raise SystemExit(f"{arguments.arm!r} is a net arm: it has no feature step, only --stage hp")
    try:
        assert_tuning_community(arguments.community, arguments.target, rule)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    selected_b_of(rule)
    is_smoke_label = label_of(arguments).startswith(SMOKE_PREFIX)
    if arguments.smoke != is_smoke_label:
        raise SystemExit("--smoke and a label starting with 'smoke' go together: a smoke run never lands in a "
                         "paper label and a paper run never skips the tag and clean-tree checks")
    validate_label_consistency(arguments, rule)
    if arguments.stage == tuning.FS_STAGE:
        if arguments.fs_record or arguments.fixed_features:
            raise SystemExit("--stage fs takes neither --fs_record nor --fixed_features")
        if arguments.range_finding:
            raise SystemExit("--range_finding is an hp study at the control features")
    else:
        if bool(arguments.fs_record) == bool(arguments.fixed_features):
            raise SystemExit("--stage hp needs exactly one of --fs_record and --fixed_features control")
        if arguments.n_trials is None:
            raise SystemExit("--stage hp needs --n_trials")
        if arguments.range_finding and (not arguments.fixed_features or arguments.space_section != "prerun"):
            raise SystemExit("--range_finding runs at --fixed_features control on --space_section prerun")


def require_committed_files(arguments, rule: dict) -> None:
    """A paper run reads the rule and the search space as committed; a smoke run may use drafts"""
    if arguments.smoke:
        return
    files = [pathlib.Path(arguments.tuning_rule)]
    if arguments.mode == "study":
        files.append(pathlib.Path(search_space_path(rule, arguments.arm)))
    try:
        tuning.assert_tracked_and_clean(files)
    except ValueError as error:
        raise SystemExit(str(error)) from error


def search_space_path(rule: dict, arm: str) -> str:
    """Search space file of the arm named by the rule (`net_search_spaces` for net arms)."""
    return rule["net_search_spaces"][arm] if arm in rule.get("tuned_net_arms", []) else rule["search_spaces"][arm]


def load_inputs_before_the_cut(community_id: int, spec: dict, rule: dict, tier: str):
    """The community's inputs truncated at the rule's tuning end (`tuning_end_local` in the rule's time zone), with
    the forecast tier unless `tier` is the analysis tier; asserts that nothing reaches past the cut."""
    cut = tuning_end_utc(rule["tuning_end_local"], rule["timezone"])
    inputs = load_truncated_inputs(community_id, spec, cut, with_forecast=tier != ANALYSIS_TIER)
    assert_before(inputs, cut)
    return inputs


def study_limits(arguments, rule: dict) -> int:
    """Number of search origins: `--n_search_origins`, else the rule's (range-finding or search section)."""
    if arguments.n_search_origins:
        return arguments.n_search_origins
    section = rule["range_finding"] if arguments.range_finding else rule["search"]
    return int(section["n_search_origins"])


def run_study_mode(arguments, rule: dict) -> int:
    """Validates the call, builds the study inputs before the tuning cut, runs (or resumes) one Optuna study and
    prints its summary; writes journal, origin cache and record under the label's output directory."""
    validate_study_arguments(arguments, rule)
    require_committed_files(arguments, rule)
    spec = load_grid_spec(rule["grid"])
    tier = arguments.tier or rule["selection_tier"]
    out_dir = out_dir_of(arguments)
    inputs = load_inputs_before_the_cut(arguments.community, spec, rule, tier)
    base_config = tuning.arm_config(spec, arguments.arm, arguments.target)
    context = tuning.base_context(arguments.community, arguments.target, arguments.arm, rule, spec, inputs, tier,
                                  arguments.n_threads, arguments.device, base_config)
    limit_torch(arguments.n_threads)
    pool = tuning.search_origin_pool(context, rule, selected_b_of(rule), arguments.holdout_split)
    search_origins = tuning.select_search_origins(context, pool, study_limits(arguments, rule),
                                                  arguments.origin_variant)
    section = arguments.space_section
    is_net = arguments.arm in rule.get("tuned_net_arms", [])
    space = tuning.load_search_space(search_space_path(rule, arguments.arm), section,
                                     int(spec["feature_lookback_hours"]),
                                     stage1_pool=() if is_net else rule["stage1_pool"][arguments.target])
    window_search = None
    if arguments.stage == tuning.HP_STAGE and rule.get("training_window_search"):
        window_search = tuning.window_search_for(rule, arguments.arm)
    settings = None
    if arguments.range_finding and not is_net:
        settings = tuning.RangeFindingSettings(int(rule["range_finding"]["tree_fit"]),
                                               tuple(rule["range_finding"]["tree_stages"]))
        if space.tree_param not in space.parameters:
            raise SystemExit(f"range-finding samples the tree count: '{space.tree_param}' is no parameter of "
                             f"section '{section}'")

    fixed_features, fs_record, source = None, None, "default"
    if arguments.stage == tuning.HP_STAGE:
        if arguments.fs_record:
            fs_record = read_tuning_record(arguments.fs_record)
            fixed_features, source = fs_record["winner"]["x_features"], "fs_winner"
        else:
            fixed_features = list(base_config["x_features"])
    if fs_record is not None:
        default_objective, default_sha = fs_record["winner"]["objective"], file_sha256(arguments.fs_record)
    else:
        rows_dir = pathlib.Path(arguments.tuning_root) / "default_rows" / tier
        default_objective = tuning.default_objective(rows_dir, arguments.community, arguments.target, arguments.arm,
                                                     search_origins, rule, tier)
        default_sha = file_sha256(tuning.default_cell_path(rows_dir, arguments.community, arguments.target,
                                                           arguments.arm,
                                                           rule, tier))

    name = study_name(arguments.arm, arguments.target, arguments.stage, arguments.community, arguments.replicate)
    cache = tuning.open_origin_cache(out_dir / "cache" / name, tuning.canonical_sha256(inputs.input_sha256),
                                     arguments.smoke)
    n_trials = arguments.n_trials or 2 ** len(space.stage1_pool)
    stop_event = tuning.install_stop_handler()
    record = tuning.RecordTarget(out_dir / "studies" / f"study_{name}.json", tuning.tuning_end_iso(rule),
                                 rule_sha256(arguments.tuning_rule), inputs.input_sha256)
    outcome = tuning.run_study(
        arguments.community, arguments.target, arguments.arm, arguments.stage, space, base_config, context,
        search_origins, n_trials,
        tuning.study_sampler_seed(rule["sampler_seed_base"], arguments.community, arguments.target, arguments.arm,
                                  arguments.stage, arguments.replicate),
        out_dir / "journals" / f"{name}.journal", cache, space.expected_device, default_objective, fixed_features,
        stop_event, spec=spec, default_source_sha256=default_sha,
        replicate=arguments.replicate, default_candidate_source=source if arguments.stage == "hp" else None,
        fs_record=fs_record, smoke=arguments.smoke, record=record, range_finding=settings,
        window_search=window_search)
    print_summary(outcome, len(search_origins), record.path)
    return 0


def print_summary(outcome: "tuning.StudyOutcome", n_origins: int, record_path) -> None:
    """Prints the trial counts, the failed-origin share, the measured device, seconds per origin and the winner."""
    n_trials = len(outcome.trials)
    failed_origins = sum(trial["n_failed_origins"] for trial in outcome.trials)
    seconds = sum(trial["fit_seconds"] + trial["predict_seconds"] for trial in outcome.trials)
    scored = max(n_trials * n_origins, 1)
    print(f"study {outcome.study_name}: trials completed {outcome.n_trials_completed}, failed "
          f"{outcome.n_trials_failed}, interrupted {outcome.n_interrupted}, resumes {outcome.n_resumes}")
    print(f"failed-origin share {failed_origins / scored:.4f}, measured device {outcome.device}, "
          f"{seconds / scored:.2f} s/origin, peak rss {outcome.peak_rss_mb:.0f} MB")
    winner = outcome.winner
    print(f"best objective {winner['objective']:.6f} ({winner['source']}) against the default row "
          f"{winner['default_objective']:.6f}; record {record_path}")


def run_default_rows_mode(arguments, rule: dict) -> int:
    """Writes the library-default row of one (community, target, arm) per tier; refuses a dirty tree without `--smoke`."""
    dirty = tuning.current_code_state()["git_dirty"]
    if dirty is not False and not arguments.smoke:
        raise SystemExit(f"--mode default_rows refuses a tree that is not clean (git_dirty={dirty}): the rows are "
                         "the reference of every winner; --smoke allows it")
    missing = [name for name in ("community", "target", "arm") if getattr(arguments, name) in (None, "")]
    if missing:
        raise SystemExit(f"--mode default_rows needs --{', --'.join(missing)}")
    task = dict(community_id=arguments.community, target=arguments.target, arm=arguments.arm)
    require_committed_files(arguments, rule)
    spec = load_grid_spec(rule["grid"])
    root = pathlib.Path(arguments.tuning_root) / "default_rows"
    limit_torch(arguments.n_threads)
    for tier in arguments.tiers.split(","):
        inputs = load_inputs_before_the_cut(task["community_id"], spec, rule, tier)
        base = tuning.base_context(task["community_id"], task["target"], task["arm"], rule, spec, inputs, tier,
                                   arguments.n_threads, arguments.device)
        result = tuning.default_row(task["community_id"], task["target"], task["arm"], rule, spec, inputs, base.origins,
                                    tier, arguments.n_threads, arguments.device)
        path = tuning.write_default_row_cell(root, task["community_id"], task["target"], task["arm"], rule, spec,
                                             result, tier, inputs)
        share = result.cost["n_failed_origins"] / max(result.cost["n_origins_scored"], 1)
        print(f"default row {path}: scored {result.cost['n_origins_scored']}, failed share {share:.4f}, "
              f"device {result.cost['device']}")
    return 0


def run_default_identity_mode(arguments, rule: dict) -> int:
    """Compares the default rows with the grid cells, writes `default_identity_report.csv` and returns 1 if they
    differ."""
    missing = [name for name in ("predictions_dir", "arms", "targets", "communities")
               if not getattr(arguments, name)]
    if missing:
        raise SystemExit(f"--mode default_identity needs --{', --'.join(missing)}")
    tiers = arguments.tiers.split(",")
    first, last = (arguments.date_range or ",".join(rule["default_identity"]["range"])).split(",")
    root = pathlib.Path(arguments.tuning_root) / "default_rows"
    community_ids = [int(community) for community in (arguments.communities or "").split(",") if community]
    report = pd.concat([tuning.default_identity_report(
        root / tier, scoring_io.resolve_predictions_dir(arguments.predictions_dir), community_ids,
        arguments.arms.split(","),
        arguments.targets.split(","),
        [tier], (first, last), rule=rule) for tier in tiers], ignore_index=True)
    destination = root / "default_identity_report.csv"
    report.to_csv(destination, index=False)
    passed = tuning.default_identity_gate(report)
    print(f"default identity: {int(report['compared'].sum())} origins compared, "
          f"{int((report['compared'] & ~report['identical']).sum())} differ, max |delta| "
          f"{report['max_abs_diff'].max()}, not compared {report.attrs.get('n_origins_not_compared', 0)}; "
          f"{'PASSED' if passed else 'FAILED'}; {destination}")
    return 0 if passed else 1


def main(argv=None) -> int:
    """Runs the selected mode; an interrupted study prints `STUDY_INCOMPLETE <study>` and returns 0."""
    arguments = parse_arguments(argv)
    if arguments.data_root:
        set_data_root(arguments.data_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rule = load_rule(arguments.tuning_rule)
    try:
        if arguments.mode == "study":
            return run_study_mode(arguments, rule)
        if arguments.mode == "default_rows":
            return run_default_rows_mode(arguments, rule)
        return run_default_identity_mode(arguments, rule)
    except tuning.StudyInterrupted as error:
        print(f"STUDY_INCOMPLETE {error.study_name}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
