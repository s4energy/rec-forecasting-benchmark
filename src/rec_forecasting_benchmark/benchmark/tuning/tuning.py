"""Tuner: one Optuna study per community x arm x target x stage, scored on the benchmark's own origins.

A trial is one parameter set fitted per search origin through `cell_runner.run_cell` (one origin at a time, so
the origin cache of `tuning_record` can sit between the fits) and scored by the pooled MAE over lead hours 24-71.
The study runs in an ask/tell loop: before every `ask` the sampler is replaced by `TPESampler(seed=f(sampler seed,
index))`, the index counting the study's trials without the interrupted ones and without the waiting ones, so a
kill and a resume reach the same trial sequence as an uninterrupted run. Everything a resume needs lives in
the journal: the commit pin, the sampler seed, the search origins and the counters are study user attributes, the
interrupted trials are a study attribute list written before the trial is finished.

No substitute values: an origin that fails twice makes its trial `FAIL`, a trial never wins with a failed
origin, a missing or failed default row stops the study. The device of a trial is read off the fitted models
(`cell_runner.model_provenance`), never off the configuration.

A resume refuses to continue under anything the study was created with: the commit, the sampler seed, the search
origins and the `pins` (rule, search space and section, base config, inputs, tier, threads, range-finding stages,
fixed features, default objective, commit of the fs record). `git_dirty` also looks at `config/`.
"""

import copy
import dataclasses
import hashlib
import json
import logging
import math
import pathlib
import resource
import signal
import subprocess
import threading
import time

import numpy as np
import optuna
import pandas as pd
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from rec_forecasting_benchmark.benchmark.run import cell_runner
from rec_forecasting_benchmark.benchmark.scoring import scoring
from rec_forecasting_benchmark.benchmark.communities.community_profile import first_trainable_origin
from rec_forecasting_benchmark.benchmark.run.grid import (
    ANALYSIS_TIER,
    NORMALISATION_RAW,
    Cell,
    all_window_levels,
    arm_config_path,
    level_hours,
    parse_window_level,
    spec_hash,
    window_hours,
)
from rec_forecasting_benchmark.benchmark.run.persistence import read_cell, write_cell, write_run_environment
from rec_forecasting_benchmark.benchmark.run.provenance_writer import SOURCE_ROOT, code_state
from rec_forecasting_benchmark.benchmark.tuning.tuned_parameters import (PROTECTED_KEYS, apply_tuned_parameters,
                                                                         assert_no_stl)
from rec_forecasting_benchmark.benchmark.tuning.tuning_transfer import assert_tuned_arm
from rec_forecasting_benchmark.benchmark.tuning.tuning_record import (
    UNMEASURED_DEVICE,
    OriginCache,
    TimeoutSymlinkLock,
    acquire_study_ownership,
    file_sha256,
    repair_journal_tail,
    study_name,
    write_tuning_record,
)
from rec_forecasting_benchmark.benchmark.tuning.tuning_windows import (
    TuningInputs,
    blocks_for_b,
    candidate_origins,
    check_record_origins,
    pilot_holdout_split,
    thin_search_origins,
    validation_origin_split,
)
from rec_forecasting_benchmark.feature_engineering import get_required_nan_cutoff, parse_features
from rec_forecasting_benchmark.model_loading import load_modelconfig_from_local_yaml

LOGGER = logging.getLogger("benchmark.tuning.tuning")
CONFIG_ROOT = SOURCE_ROOT.parent / "config"
UNMEASURED_MODEL_CLASS = UNMEASURED_DEVICE
_FS_FLAG_PREFIX = "use_"
_OBJECTIVE_FIRST_LEAD_HOUR = 24
_OBJECTIVE_LAST_LEAD_HOUR = 71
_MIN_TREE_COUNT = 50
INTERRUPTED_ATTRIBUTE = "interrupted_numbers"
FS_STAGE, HP_STAGE = "fs", "hp"
_DEFAULT_SOURCES = ("default", "fs_winner")
ORIGIN_VARIANTS = ("spread", "all", "last")
_FIXED_AT_ONE_KEYS = frozenset({"subsample", "colsample_bytree", "feature_fraction", "bagging_fraction"})
_FIXED_AT_ONE_ARMS = ("xgboost", "lightgbm")
_REFUSED_SPACE_KEYS = PROTECTED_KEYS | {"tree_method", "optimized_prediction_length", "prediction_length"}
_SPACE_TOP_LEVEL_KEYS = ("arm", "expected_device", "tree_param", "fixed", "sections")
_PARAMETER_KEYS = ("type", "low", "high", "log")
_ZERO_OR_LOG_KEYS = ("type", "zero_level", "low", "high", "log")
_ZERO_FLAG_SUFFIX = "__is_zero"
WINDOW_PARAMETER = "window"
NET_ARMS = ("lstm", "patchtst")
_NET_CONTEXT_PARAMETER = {"lstm": "sequence_length", "patchtst": "context_length"}
_NET_DESCRIPTORS = {"loss": "l1", "optimiser": "adam"}
_MAX_CONSECUTIVE_DISCARDS = 50
_PROVENANCE_RECORD_KEYS = ("git_commit", "git_dirty", "git_tag", "device", "model_class", "written_at", "peak_rss_mb")
_STAGE_COLUMN = "n_trees"
_CONTEXT_LOG_ATTRIBUTES = ("configured_context_length", "effective_context_lengths", "context_mismatch_share")


class StudyInterrupted(RuntimeError):
    """The stop event was set (USR1): the work done so far is flushed, the study is incomplete"""

    def __init__(self, message: str, study_name: str | None = None):
        super().__init__(message)
        self.study_name = study_name


class StudyCommitMismatch(RuntimeError):
    """A resumed journal was started at another git commit than the current code."""
    pass


class DeviceMismatch(RuntimeError):
    """A trial was fitted on another device than the search space expects."""
    pass


@dataclasses.dataclass(frozen=True)
class SearchSpace:
    """One section of a search-space YAML, as `load_search_space` checked it."""
    arm: str
    expected_device: str
    tree_param: str | None
    fixed: dict
    parameters: dict
    section: str
    stage1_pool: tuple
    space_sha256: str
    sources: dict


@dataclasses.dataclass(frozen=True)
class WindowSearch:
    """The training window as a sampled parameter: the levels, and for the nets the name of the context parameter
    and the fewest training windows (samples) a (window, context) pair must leave"""
    levels: tuple
    context_parameter: str | None = None
    min_training_windows: int | None = None


@dataclasses.dataclass
class EvalResult:
    """Predictions and per-origin cost of one parameter set over the search origins (`evaluate_config`)."""
    predictions: pd.DataFrame
    devices: list[str]
    n_failed: int
    seconds: float
    fit_seconds: float
    predict_seconds: float
    model_classes: list[str] = dataclasses.field(default_factory=list)
    staged_frames: dict | None = None
    effective_context_lengths: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class RecordTarget:
    """Where a study record is written, with the tuning end, rule hash and input hashes it carries."""
    path: pathlib.Path
    tuning_end: str
    rule_sha256: str
    input_sha256: dict


@dataclasses.dataclass(frozen=True)
class RangeFindingSettings:
    """Range finding: every trial fits `tree_fit` trees and is scored at each tree count of `stages`."""
    tree_fit: int
    stages: tuple


@dataclasses.dataclass
class StudyOutcome:
    """Result of one finished study: the content of its study record before the tuning end and hashes are added."""
    study_name: str
    stage: str
    arm: str
    target: str
    community_id: int
    replicate: int
    device: str | None
    model_class: str | None
    seed: dict
    config: dict
    search_origins: list[str]
    n_trials_completed: int
    n_trials_failed: int
    n_resumes: int
    n_interrupted: int
    n_stale_locks_removed: int
    journal_tail_repairs: list
    trials: list[dict]
    default_row: dict
    winner: dict
    fixed_features: list | None
    peak_rss_mb: float
    git_commit: str
    git_dirty: bool
    git_tag: str | None
    context_mismatch_share: float | None = None

    def record_parts(self, tuning_end: str, rule_sha256: str, input_sha256: dict) -> tuple[dict, dict]:
        """The study record split into (outcome, provenance) for `write_tuning_record`; raises ValueError when no
        origin was fitted (no measured device)."""
        if self.device is None or self.model_class is None:
            raise ValueError(f"{self.study_name}: no origin was fitted, so no device was measured and no study "
                             "record can be written")
        full = dict(
            study_name=self.study_name, arm=self.arm, target=self.target, stage=self.stage,
            community_id=self.community_id, replicate=self.replicate, git_commit=self.git_commit,
            git_dirty=self.git_dirty, git_tag=self.git_tag,
            device=self.device, model_class=self.model_class, seed=self.seed, config=self.config,
            tuning_end=tuning_end, rule_sha256=rule_sha256, search_origins=self.search_origins,
            input_sha256=input_sha256, n_trials_completed=self.n_trials_completed,
            n_trials_failed=self.n_trials_failed, n_resumes=self.n_resumes, n_interrupted=self.n_interrupted,
            n_stale_locks_removed=self.n_stale_locks_removed, journal_tail_repairs=self.journal_tail_repairs,
            trials=self.trials, default_row=self.default_row, winner=self.winner,
            fixed_features=self.fixed_features, peak_rss_mb=self.peak_rss_mb)
        if self.context_mismatch_share is not None:
            full["context_mismatch_share"] = self.context_mismatch_share
        provenance = {key: full.pop(key) for key in _PROVENANCE_RECORD_KEYS if key in full}
        return full, provenance

    def record_dict(self, tuning_end: str, rule_sha256: str, input_sha256: dict) -> dict:
        """The study record as one dict, without validating or writing it."""
        outcome, provenance = self.record_parts(tuning_end, rule_sha256, input_sha256)
        return {**outcome, **provenance}

    def write_record(self, target: RecordTarget) -> dict:
        """Writes the study record to `target.path` (validated, atomic) and returns it."""
        outcome, provenance = self.record_parts(target.tuning_end, target.rule_sha256, target.input_sha256)
        return write_tuning_record(target.path, outcome, provenance)


def _status_dirty(directory) -> bool | None:
    try:
        completed = subprocess.run(["git", "-C", str(directory), "status", "--porcelain", "--untracked-files=no",
                                    "--", str(directory)], capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return None
    return bool(completed.stdout.strip())


def current_code_state() -> dict:
    """`code_state()` looks at `src/` only; the rule, the search spaces and the arm configs live in `config/`"""
    state = code_state()
    if state["git_dirty"] is False:
        state["git_dirty"] = _status_dirty(CONFIG_ROOT)
    return state


def assert_tracked_and_clean(paths) -> None:
    """Every path is a file git tracks and has no uncommitted change; an ignored draft is neither"""
    problems = []
    for path in map(pathlib.Path, paths):
        directory = path.resolve().parent
        tracked = subprocess.run(["git", "-C", str(directory), "ls-files", "--error-unmatch", path.name],
                                 capture_output=True, text=True)
        if tracked.returncode != 0:
            problems.append(f"{path} is not tracked by git (missing, untracked or ignored)")
            continue
        changed = subprocess.run(["git", "-C", str(directory), "status", "--porcelain", "--", path.name],
                                 capture_output=True, text=True)
        if changed.returncode != 0 or changed.stdout.strip():
            problems.append(f"{path} has uncommitted changes (or its state cannot be read)")
    if problems:
        raise ValueError("; ".join(problems) + ": a paper run reads committed files only")


def git_tag_of_head() -> str | None:
    """The tag that points exactly at HEAD of the source checkout, or None (no tag, or no git)."""
    try:
        completed = subprocess.run(["git", "-C", str(SOURCE_ROOT), "describe", "--exact-match", "--tags", "HEAD"],
                                   capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return completed.stdout.strip() or None


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MiB (Linux reports `ru_maxrss` in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def install_stop_handler() -> threading.Event:
    """Returns an event that SIGUSR1 sets; the trial loop checks it between origins and stops the study."""
    event = threading.Event()
    signal.signal(signal.SIGUSR1, lambda signal_number, frame: event.set())
    return event


def study_sampler_seed(base: int, community_id: int, target: str, arm: str, stage: str, replicate: int) -> int:
    """Sampler seed of one study: the first 4 bytes of the sha256 of its identity, so it does not depend on run
    order."""
    digest = hashlib.sha256(f"{base}|{community_id}|{target}|{arm}|{stage}|{replicate}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def trial_seed(sampler_seed: int, index: int) -> int:
    """TPE sampler seed before the `index`-th counted trial, derived from the study's sampler seed."""
    return int.from_bytes(hashlib.sha256(f"{sampler_seed}|{index}".encode()).digest()[:4], "big")


def canonical_sha256(payload) -> str:
    """Hex sha256 of `payload` as sorted-key JSON (non-JSON values as `str`)."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _check_categorical(name: str, definition: dict, where: str) -> None:
    choices = definition.get("choices")
    if (set(definition) != {"type", "choices"} or not isinstance(choices, list) or not choices
            or len(set(map(repr, choices))) != len(choices)
            or any(isinstance(choice, bool) or not isinstance(choice, (int, float, str)) for choice in choices)):
        raise ValueError(f"{where}: categorical parameter '{name}' needs 'choices', a non-empty list of distinct "
                         f"numbers or strings, got {definition!r}")


def _check_parameter(name: str, definition: dict, where: str) -> None:
    if isinstance(definition, dict) and definition.get("type") == "categorical":
        _check_categorical(name, definition, where)
        return
    zero_or_log = isinstance(definition, dict) and definition.get("type") == "float_or_zero"
    keys = _ZERO_OR_LOG_KEYS if zero_or_log else _PARAMETER_KEYS
    if not isinstance(definition, dict) or any(key not in definition for key in keys):
        raise ValueError(f"{where}: parameter '{name}' must define {keys}, got {definition!r}")
    if definition["type"] not in ("float", "int", "float_or_zero"):
        raise ValueError(f"{where}: parameter '{name}' has type {definition['type']!r}, expected float, int, "
                         "float_or_zero or categorical")
    low, high = definition["low"], definition["high"]
    numbers = (int, float)
    if any(isinstance(value, bool) or not isinstance(value, numbers) or not math.isfinite(value)
           for value in (low, high)):
        raise ValueError(f"{where}: parameter '{name}' needs finite numeric bounds, got {low!r}, {high!r}")
    if not low < high:
        raise ValueError(f"{where}: parameter '{name}' has low {low} not below high {high}")
    if not isinstance(definition["log"], bool):
        raise ValueError(f"{where}: parameter '{name}' needs a boolean 'log'")
    if definition["log"] and low <= 0:
        raise ValueError(f"{where}: parameter '{name}' is on a log scale with low {low} <= 0")
    if zero_or_log:
        zero_level = definition["zero_level"]
        if isinstance(zero_level, bool) or not isinstance(zero_level, numbers) or not math.isfinite(zero_level):
            raise ValueError(f"{where}: parameter '{name}' needs a finite numeric zero_level, got {zero_level!r}")


def _check_pool(stage1_pool, grid_feature_lookback: int, where: str) -> tuple:
    for feature in stage1_pool:
        if "_stl" in feature:
            raise ValueError(f"{where}: stage-1 candidate '{feature}' is a decomposed feature ('_stl')")
        needed = cell_runner.config_feature_lookback({"x_features": [feature]})
        if needed > grid_feature_lookback:
            raise ValueError(f"{where}: stage-1 candidate '{feature}' needs a lookback of {needed} h, the grid's "
                             f"feature lookback is {grid_feature_lookback} h; it would move origin admission")
    return tuple(stage1_pool)


def load_search_space(path, section: str, grid_feature_lookback: int = 48, stage1_pool=()) -> SearchSpace:
    """The search space of one arm. Refuses everything the benchmark owns (objective, device, seed, threads,
    prediction length), every device-changing key, a fixed key that is also sampled, a fixed-at-1.0 parameter in an
    xgboost/lightgbm space, a catboost `bagging_temperature` without `bootstrap_type: Bayesian`, a tree count on a
    log scale or below 50, and a stage-1 candidate that is decomposed or looks further back than the grid does."""
    where = str(path)
    with open(path, encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if not isinstance(content, dict):
        raise ValueError(f"{where}: search space file is not a mapping")
    missing = [key for key in _SPACE_TOP_LEVEL_KEYS if key not in content]
    if missing:
        raise ValueError(f"{where}: search space lacks keys {missing} (expected_device decides the device check)")
    if not isinstance(content["expected_device"], str) or not content["expected_device"]:
        raise ValueError(f"{where}: expected_device must be a non-empty string")
    if section not in content["sections"]:
        raise KeyError(f"{where}: no section '{section}', sections {sorted(content['sections'])}")
    parameters = {name: dict(definition) for name, definition in content["sections"][section].items()}
    fixed = dict(content["fixed"] or {})
    is_net = content["arm"] in NET_ARMS
    if is_net:
        for key, built_in in _NET_DESCRIPTORS.items():
            if key in fixed and fixed.pop(key) != built_in:
                raise ValueError(f"{where}: the {content['arm']} model has '{key}' {built_in!r} built in, the "
                                 "space may not declare another")
    for name, definition in parameters.items():
        _check_parameter(name, definition, where)
    for key in (*parameters, *fixed):
        if key in _REFUSED_SPACE_KEYS:
            raise ValueError(f"{where}: the key '{key}' belongs to the benchmark or changes the device and may "
                             "neither be sampled nor fixed")
    also_sampled = sorted(set(fixed) & set(parameters))
    if also_sampled:
        raise ValueError(f"{where}: fixed keys {also_sampled} are also sampled")
    if content["arm"] in _FIXED_AT_ONE_ARMS:
        offending = sorted(set(parameters) & _FIXED_AT_ONE_KEYS)
        if offending:
            raise ValueError(f"{where}: {offending} are fixed at 1.0 for {content['arm']} and may not be sampled")
    if "bagging_temperature" in parameters and fixed.get("bootstrap_type") != "Bayesian":
        raise ValueError(f"{where}: bagging_temperature is silently ignored without bootstrap_type: Bayesian "
                         "fixed in the same file")
    tree_param = content["tree_param"]
    if is_net:
        if tree_param is not None:
            raise ValueError(f"{where}: a net arm has no tree count, tree_param must be null, got {tree_param!r}")
    else:
        _check_tree_param(tree_param, parameters, section, where)
    return SearchSpace(arm=content["arm"], expected_device=content["expected_device"], tree_param=tree_param,
                       fixed=fixed, parameters=parameters, section=section,
                       stage1_pool=_check_pool(stage1_pool, grid_feature_lookback, where),
                       space_sha256=file_sha256(path), sources=dict(content.get("sources") or {}))


def _check_tree_param(tree_param, parameters: dict, section: str, where: str) -> None:
    if tree_param not in parameters:
        raise ValueError(f"{where}: tree_param '{tree_param}' is not a parameter of section '{section}'")
    tree = parameters[tree_param]
    if tree["type"] != "int" or tree["log"]:
        raise ValueError(f"{where}: the tree count '{tree_param}' must be an integer on a linear scale, not log")
    if tree["low"] < _MIN_TREE_COUNT:
        raise ValueError(f"{where}: the tree count '{tree_param}' starts at {tree['low']}, below {_MIN_TREE_COUNT}")


def suggest(trial, space: SearchSpace, stage: str = HP_STAGE) -> dict:
    """Draws one trial's raw Optuna parameters: for `fs` one `use_<feature>` flag per pool feature, for `hp` every
    parameter of the space (a `float_or_zero` parameter adds its zero flag); see `resolve_parameters`."""
    if stage == FS_STAGE:
        return {f"{_FS_FLAG_PREFIX}{name}": trial.suggest_categorical(f"{_FS_FLAG_PREFIX}{name}", [False, True])
                for name in space.stage1_pool}
    sampled = {}
    for name, definition in space.parameters.items():
        kind = definition["type"]
        if kind == "categorical":
            sampled[name] = trial.suggest_categorical(name, definition["choices"])
        elif kind == "float_or_zero":
            flag = f"{name}{_ZERO_FLAG_SUFFIX}"
            sampled[flag] = trial.suggest_categorical(flag, [True, False])
            sampled[name] = trial.suggest_float(name, definition["low"], definition["high"], log=definition["log"])
        elif kind == "float":
            sampled[name] = trial.suggest_float(name, definition["low"], definition["high"], log=definition["log"])
        else:
            sampled[name] = trial.suggest_int(name, definition["low"], definition["high"], log=definition["log"])
    return sampled


def _raw_parameter_names(space: SearchSpace) -> set:
    names = set()
    for name, definition in space.parameters.items():
        names.add(name)
        if definition["type"] == "float_or_zero":
            names.add(f"{name}{_ZERO_FLAG_SUFFIX}")
    return names


def resolve_parameters(space: SearchSpace, raw: dict) -> dict:
    """The model parameters of the Optuna parameters `suggest` drew: a `float_or_zero` parameter becomes its zero
    level when its flag is set; the flag is no model parameter, and neither is the window"""
    resolved = {}
    for name, definition in space.parameters.items():
        if definition["type"] == "float_or_zero" and raw[f"{name}{_ZERO_FLAG_SUFFIX}"]:
            resolved[name] = definition["zero_level"]
        else:
            resolved[name] = raw[name]
    return resolved


def window_search_for(rule: dict, arm: str) -> WindowSearch:
    """The levels of `training_window_search` for a tuned arm; tft and every untuned arm are refused"""
    assert_tuned_arm(rule, arm)
    search = rule["training_window_search"]
    if arm in NET_ARMS:
        coupling = search["nets_context_coupling"]
        return WindowSearch(tuple(search["levels"]["nets"]), _NET_CONTEXT_PARAMETER[arm],
                            int(coupling["min_training_windows"]))
    return WindowSearch(tuple(search["levels"]["trees"]))


def invalid_pair_reason(search: WindowSearch, window_hours_: int, context_hours: int, horizon_hours: int
                        ) -> str | None:
    """Why a (window, context) pair is invalid, None when it is valid. The encoder is never shrunk: the caller
    discards a pair that leaves fewer than `min_training_windows` samples."""
    if search.min_training_windows is None:
        return None
    samples = window_hours_ - context_hours - horizon_hours + 1
    if samples < search.min_training_windows:
        return (f"context {context_hours} h and horizon {horizon_hours} h leave {samples} training windows in a "
                f"{window_hours_} h window, fewer than {search.min_training_windows}")
    return None


def context_for_window(base: "cell_runner.CellContext", window: str, spec: dict) -> "cell_runner.CellContext":
    """The base context trained on `window`: cell label, level, hours and `train_window_size` change, the frame, the
    masks and the origins are shared (origins valid at the base window are valid at every shorter one)"""
    level = all_window_levels(spec).get(window) or parse_window_level(window)
    hours = level_hours(level, base.cell.target)
    if hours is None or hours % 168:
        raise ValueError(f"training window {window!r} must be a whole number of weeks")
    config = copy.deepcopy(base.model_config)
    config["train_window_size"] = int(hours)
    return dataclasses.replace(base, cell=dataclasses.replace(base.cell, window=window), window_level=level,
                               window_hours=int(hours), model_config=config)


def fs_subsets(pool) -> list[dict]:
    """All 2^k subsets in a fixed order: bit i of the running number switches pool feature i"""
    pool = list(pool)
    return [{f"{_FS_FLAG_PREFIX}{name}": bool(number >> position & 1) for position, name in enumerate(pool)}
            for number in range(2 ** len(pool))]


def features_for_flags(control_features, pool, flags: dict) -> list[str]:
    """The control features followed by the pool features whose `use_<feature>` flag is set; raises ValueError when
    a selected pool feature is already a control feature."""
    selected = [name for name in pool if flags[f"{_FS_FLAG_PREFIX}{name}"]]
    duplicated = sorted(set(selected) & set(control_features))
    if duplicated:
        raise ValueError(f"pool features {duplicated} are already control features")
    return [*control_features, *selected]


def arm_config(spec: dict, arm: str, target: str) -> dict:
    """The model config YAML of `arm` and `target`, found through the grid's `arm_config_pattern`."""
    return load_modelconfig_from_local_yaml(str(arm_config_path(spec, arm, target)))


def base_context(community_id: int, target: str, arm: str, rule: dict, spec: dict, inputs: TuningInputs, tier: str,
                 n_threads: int, device: str | None = None, model_config: dict | None = None
                 ) -> "cell_runner.CellContext":
    """Context over the community's candidate origins on the truncated inputs. On the analysis tier no forecast
    frames are passed, so the AIFS gap rule is off and the pre-AIFS origins stay; the aifs tier gets
    the frames and the rule."""
    window = rule["training_window"]
    hours = window_hours(window)
    if hours is None or hours % 168:
        raise ValueError(f"training window {window!r} must be a whole number of weeks for the first trainable origin")
    lookback = int(spec["feature_lookback_hours"])
    first = first_trainable_origin(inputs.hourly["time"].min(), hours // 168, lookback)
    candidates = candidate_origins(first, rule["tuning_end_local"], rule["horizon_hours"], rule["timezone"])
    if len(candidates) == 0:
        raise ValueError(f"community {community_id}: no candidate origin before the cut {rule['tuning_end_local']}")
    frames = None
    if tier != ANALYSIS_TIER:
        frames = inputs.forecast_frames
        if frames is None:
            raise FileNotFoundError(f"community {community_id}: tier '{tier}' needs forecast frames, none were loaded")
    cell = Cell(community_id, target, arm, tier, window, int(rule["model_seed"]), NORMALISATION_RAW)
    level = all_window_levels(spec).get(window) or parse_window_level(window)
    return cell_runner.build_cell_context(
        cell, spec, model_config or arm_config(spec, arm, target), inputs.hourly, inputs.weather, frames,
        str(candidates[0].date()), str(candidates[-1].date()), n_threads=n_threads, device=device,
        window_level=level, feature_lookback_hours=lookback)


def context_for_config(base: "cell_runner.CellContext", model_config: dict, spec: dict
                       ) -> "cell_runner.CellContext":
    """The base context with a different model config: every config dependent field is recomputed, the frame, the
    masks and the origins are shared. The registry, feature and lookback checks of `build_cell_context` repeat."""
    device = base.model_config["model_params"].get("device")
    config = cell_runner.prepare_model_config(
        model_config, base.arm_spec, base.cell, spec.get("seed_parameter", "random_state"), base.n_threads,
        device, base.window_hours)
    if config.get("target_feature") != base.target_column:
        raise ValueError(f"{base.cell.cell_id}: config targets '{config.get('target_feature')}', the cell "
                         f"'{base.target_column}'")
    names = list(dict.fromkeys(config["x_features"]))
    assert_no_stl(names)
    cell_runner.probe_registry(config)
    parsed = parse_features(names)
    cutoff = int(get_required_nan_cutoff(parsed, frequency=cell_runner.HOURLY)) if names else 0
    if base.feature_lookback_hours < cutoff:
        raise ValueError(f"{base.cell.cell_id}: the config's features need {cutoff} h, the grid's feature "
                         f"lookback is {base.feature_lookback_hours} h")
    return dataclasses.replace(base, model_config=config, x_feature_names=names,
                               parsed_features=parsed, arm_nan_cutoff=cutoff)


def with_origins(context: "cell_runner.CellContext", origins) -> "cell_runner.CellContext":
    """Copy of `context` that runs on `origins`."""
    return dataclasses.replace(context, origins=pd.DatetimeIndex(origins))


def admitted_origins(context: "cell_runner.CellContext", origins) -> pd.DatetimeIndex:
    """Origins `build_origin_inputs` accepts; the criteria are arm and tier independent"""
    origins = pd.DatetimeIndex(origins)
    kept = [origin for origin in origins if cell_runner.build_origin_inputs(context, origin)[1] is None]
    return pd.DatetimeIndex(kept, tz=origins.tz) if kept else origins[:0]


def select_search_origins(context: "cell_runner.CellContext", origins, n_origins: int,
                          variant: str = "spread") -> pd.DatetimeIndex:
    """Thinning over the origins admitted on the truncated frame, so the study scores `n_origins`"""
    if variant not in ORIGIN_VARIANTS:
        raise ValueError(f"origin variant {variant!r} not in {ORIGIN_VARIANTS}")
    admitted = admitted_origins(context, origins)
    if variant == "all":
        return admitted
    if variant == "last":
        return admitted[-n_origins:]
    return thin_search_origins(admitted, n_origins)


def search_origin_pool(context: "cell_runner.CellContext", rule: dict, n_check_blocks: int,
                       holdout_split: bool = False) -> pd.DatetimeIndex:
    """The community's search origins S for B check blocks (S_p without the pilot's hold-out blocks), before
    thinning. The split is the rule's calendar; nobody builds the block list by hand."""
    split = validation_origin_split(context.origins[0], rule["tuning_end_local"],
                                    blocks_for_b(rule, n_check_blocks), rule["horizon_hours"], rule["timezone"])
    pool = split["search"]
    if holdout_split:
        pool = pilot_holdout_split(pool, rule["pilot"]["holdout_blocks"], rule["tuning_end_local"],
                                   rule["horizon_hours"], rule["timezone"])["search_pilot"]
    check_record_origins(pool, split)
    return pool


def cache_params_key(context: "cell_runner.CellContext", sampled_tree_count: int | None = None) -> str:
    """Everything that decides the predictions of an origin besides the origin and the inputs. A range-finding
    trial fits the maximum tree count and is scored at its sampled count: the cached rows hold that stage, so the
    sampled count is part of the key; without a sampled count the key is that of the context alone."""
    payload = dict(
        model_config=context.model_config,
        cell=context.cell.as_dict(), window_hours=context.window_hours,
        feature_lookback_hours=context.feature_lookback_hours, horizon_hours=context.horizon_hours,
        forecast_gap_rule_applied=context.forecast_gap_rule_applied)
    if sampled_tree_count is not None:
        payload["sampled_tree_count"] = int(sampled_tree_count)
    return OriginCache.params_key(payload)


def open_origin_cache(root, input_sha256: str, smoke: bool = False) -> OriginCache:
    """The cache of the current commit; the real `git_dirty` is passed on, a dirty tree needs `smoke`"""
    state = current_code_state()
    return OriginCache(root, state["git_commit"], input_sha256, git_dirty=state["git_dirty"] is not False,
                       allow_dirty=smoke)


def objective_value(predictions: pd.DataFrame) -> float:
    """MAE in kWh per hour, pooled over (origin, lead hour 24..71); NaN if any row failed. The rows are scored as
    the benchmark scores them: null truth dropped, generation
    predictions clipped at 0, consumption left as it is. Needs the `target` column."""
    if predictions.empty:
        raise ValueError("no predictions to score")
    if predictions["failed"].astype(bool).any():
        return float("nan")
    prepared = scoring.prepare_predictions(predictions)
    scored = prepared[prepared["lead_hour"].between(_OBJECTIVE_FIRST_LEAD_HOUR, _OBJECTIVE_LAST_LEAD_HOUR)]
    return float(np.mean(np.abs(scored["prediction"].to_numpy(float) - scored["truth"].to_numpy(float))))


def _origin_cost(result: "cell_runner.CellResult") -> dict:
    return dict(fit_seconds=float(result.cost["fit_seconds"]), predict_seconds=float(result.cost["predict_seconds"]),
                effective_context_length=result.cost.get("effective_context_length"))


def context_mismatch_share(effective_context_lengths: dict, configured_context_length: int) -> float | None:
    """The share of measured origins whose fitted model used another context than the configured one; None when no
    origin carries a measurement (a model that exposes no context length reports none)"""
    measured = [value for value in effective_context_lengths.values() if value is not None]
    if not measured:
        return None
    return sum(int(value) != int(configured_context_length) for value in measured) / len(measured)


def _require_per_origin_refit(context: "cell_runner.CellContext") -> None:
    refit = context.arm_spec.get("refit", cell_runner.REFIT_PER_ORIGIN)
    if refit != cell_runner.REFIT_PER_ORIGIN:
        raise ValueError(f"{context.cell.arm}: refit '{refit}' fits once for the whole cell, so there is no fit "
                         "per origin to cache or to interrupt between; the tuner refuses it")


def _require_aware(origins) -> pd.DatetimeIndex:
    origins = pd.DatetimeIndex(origins)
    if origins.tz is None:
        raise ValueError("origins must be tz-aware: a naive origin has no place in the cache key or the record")
    return origins


def _stop_if_requested(stop_event) -> None:
    if stop_event is not None and stop_event.is_set():
        raise StudyInterrupted("stop requested")


def _not_admitted(origin, reason) -> ValueError:
    return ValueError(f"origin {origin} is not admitted ({reason}); the search origins must be admitted origins")


def _summarise(frames: list[pd.DataFrame], costs: list[dict], staged: dict | None = None) -> EvalResult:
    predictions = pd.concat(frames, ignore_index=True)
    fitted = predictions[~predictions["failed"].astype(bool)]
    failed_origins = predictions.loc[predictions["failed"].astype(bool), "origin"].nunique()
    fit_seconds = float(sum(cost["fit_seconds"] for cost in costs))
    predict_seconds = float(sum(cost["predict_seconds"] for cost in costs))
    return EvalResult(
        predictions=predictions, devices=sorted(fitted["device"].unique()), n_failed=int(failed_origins),
        seconds=fit_seconds + predict_seconds, fit_seconds=fit_seconds, predict_seconds=predict_seconds,
        model_classes=sorted(fitted["model_class"].unique()), staged_frames=staged)


def evaluate_config(context: "cell_runner.CellContext", origins, cache: OriginCache, params_key: str,
                    stop_event=None) -> EvalResult:
    """Every origin through the cache or through `run_cell` on that single origin. A failed origin (two attempts
    raised) comes back flagged and is not cached, so the next run retries it. `stop_event` is checked before each
    origin: everything finished is already on disk, then `StudyInterrupted` is raised."""
    _require_per_origin_refit(context)
    origins = _require_aware(origins)
    frames, costs = [], []
    for origin in origins:
        _stop_if_requested(stop_event)
        hit = cache.get(params_key, origin)
        if hit is not None:
            frames.append(hit["rows"])
            costs.append(hit["cost"])
            continue
        result = cell_runner.run_cell(with_origins(context, [origin]))
        if result.predictions.empty:
            raise _not_admitted(origin, ", ".join(reason for _, reason in result.skipped))
        cost = _origin_cost(result)
        if not result.predictions["failed"].astype(bool).any():
            cache.put(params_key, origin, result.predictions, cost)
        frames.append(result.predictions)
        costs.append(cost)
    summary = _summarise(frames, costs)
    summary.effective_context_lengths = {
        origin.isoformat(): cost.get("effective_context_length")
        for origin, cost in zip(origins, costs)}
    return summary


def _truncated_stages(stages) -> tuple:
    stages = tuple(int(stage) for stage in stages)
    if not stages or list(stages) != sorted(set(stages)):
        raise ValueError(f"tree stages must be strictly increasing, got {stages}")
    return stages


def _fitted_tree_count(inner) -> int:
    import catboost
    import lightgbm
    import xgboost

    try:
        if isinstance(inner, xgboost.XGBModel):
            return int(inner.get_booster().num_boosted_rounds())
        if isinstance(inner, lightgbm.LGBMModel):
            return int(inner.booster_.current_iteration())
        if isinstance(inner, catboost.CatBoost):
            return int(inner.tree_count_)
    except Exception as error:  # noqa: BLE001 - libraries raise their own NotFitted types
        raise ValueError(f"the booster is not fitted ({type(error).__name__}: {error})") from error
    raise TypeError(f"{type(inner).__name__} is not an xgboost, lightgbm or catboost model")


class TruncatedBooster:
    """The first `n_trees` trees of a fitted booster behind the plain `predict(X)` the recursive predictor calls"""

    def __init__(self, inner, n_trees: int):
        if n_trees < 1:
            raise ValueError(f"n_trees must be at least 1, got {n_trees}")
        fitted = _fitted_tree_count(inner)
        if n_trees > fitted:
            raise ValueError(f"{n_trees} trees asked, {fitted} fitted")
        self.inner = inner
        self.n_trees = int(n_trees)

    def predict(self, features):
        """Prediction of the first `n_trees` trees (XGBoost, LightGBM or CatBoost)."""
        import catboost
        import lightgbm
        import xgboost

        if isinstance(self.inner, xgboost.XGBModel):
            return self.inner.predict(features, iteration_range=(0, self.n_trees))
        if isinstance(self.inner, lightgbm.LGBMModel):
            return self.inner.predict(features, num_iteration=self.n_trees)
        if isinstance(self.inner, catboost.CatBoost):
            return self.inner.predict(features, ntree_end=self.n_trees)
        raise TypeError(f"{type(self.inner).__name__} cannot be truncated")


def staged_predictions(model, context: "cell_runner.CellContext", inputs: "cell_runner.OriginInputs", stages
                       ) -> dict[int, np.ndarray]:
    """Recursive 72 h prediction of one fitted booster at each tree count of `stages` (range-finding only)"""
    original = model.model
    predictions = {}
    try:
        for stage in _truncated_stages(stages):
            model.model = TruncatedBooster(original, stage)
            predictions[stage] = cell_runner.predict_arm(model, context, inputs)
    finally:
        model.model = original
    return predictions


def _staged_origin(context: "cell_runner.CellContext", origin, stages: tuple):
    """One origin fitted once and predicted at every stage; retried once like `run_cell`, never filled"""
    inputs, reason = cell_runner.build_origin_inputs(context, origin)
    if reason is not None:
        raise _not_admitted(origin, reason)
    last_error, retried = None, False
    for _ in range(1 + cell_runner.FIT_RETRIES):
        started = time.perf_counter()
        try:
            model, _ = cell_runner.fit_arm(context, inputs)
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            predictions = staged_predictions(model, context, inputs, stages)
            predict_seconds = time.perf_counter() - started
        except (cell_runner.ArmCannotHonourCell, cell_runner.TrainingWeatherLeak):
            raise
        except Exception as error:  # noqa: BLE001 - retry once, then record failed
            LOGGER.warning("%s: origin %s raised %s: %s", context.cell.cell_id, origin, type(error).__name__, error)
            last_error, retried = error, True
            continue
        device, model_class = cell_runner.model_provenance(model, context)
        frames = [cell_runner.prediction_rows(context, inputs, predictions[stage], False, device, model_class,
                                              retried).assign(**{_STAGE_COLUMN: stage}) for stage in stages]
        return pd.concat(frames, ignore_index=True), dict(fit_seconds=fit_seconds, predict_seconds=predict_seconds)
    LOGGER.error("%s: origin %s failed twice (%s)", context.cell.cell_id, origin, last_error)
    device, model_class = cell_runner.model_provenance(None, context)
    nan_prediction = np.full(context.horizon_hours, np.nan)
    frames = [cell_runner.prediction_rows(context, inputs, nan_prediction, True, device, model_class,
                                          True).assign(**{_STAGE_COLUMN: stage}) for stage in stages]
    return pd.concat(frames, ignore_index=True), dict(fit_seconds=0.0, predict_seconds=0.0)


def evaluate_config_staged(context: "cell_runner.CellContext", origins, cache: OriginCache, params_key: str,
                           settings: RangeFindingSettings, stop_event=None, objective_trees: int | None = None
                           ) -> EvalResult:
    """Range-finding evaluation: one fit with `settings.tree_fit` trees, scored at every stage of the settings and
    at `objective_trees` (the trial's sampled tree count; default `tree_fit`). `predictions` holds the rows at
    `objective_trees`, which is what the TPE objective is computed from; `staged_frames` maps each scored tree
    count (the stages plus `objective_trees`) to its rows."""
    _require_per_origin_refit(context)
    origins = _require_aware(origins)
    stages = _truncated_stages(settings.stages)
    if settings.tree_fit not in stages:
        raise ValueError(f"tree_fit {settings.tree_fit} is not one of the stages {stages}")
    objective_trees = settings.tree_fit if objective_trees is None else int(objective_trees)
    if not 1 <= objective_trees <= settings.tree_fit:
        raise ValueError(f"the sampled tree count {objective_trees} is outside 1..tree_fit {settings.tree_fit}: "
                         "the fit holds tree_fit trees, a larger count cannot be scored")
    stages = _truncated_stages(sorted({*stages, objective_trees}))
    frames, costs = [], []
    for origin in origins:
        _stop_if_requested(stop_event)
        hit = cache.get(params_key, origin)
        if hit is None:
            rows, cost = _staged_origin(context, origin, stages)
            if not rows["failed"].astype(bool).any():
                cache.put(params_key, origin, rows, cost)
        else:
            rows, cost = hit["rows"], hit["cost"]
            if set(rows[_STAGE_COLUMN].unique()) != set(stages):
                raise ValueError(f"the cached rows of origin {origin} hold the tree counts "
                                 f"{sorted(rows[_STAGE_COLUMN].unique())}, this evaluation needs {list(stages)}")
        frames.append(rows)
        costs.append(cost)
    everything = pd.concat(frames, ignore_index=True)
    staged = {stage: everything[everything[_STAGE_COLUMN] == stage].drop(columns=_STAGE_COLUMN).reset_index(drop=True)
              for stage in stages}
    return _summarise([staged[objective_trees]], costs, staged)


def default_row(community_id: int, target: str, arm: str, rule: dict, spec: dict, inputs: TuningInputs, origins,
                tier: str, n_threads: int = 1, device: str | None = None, model_config: dict | None = None
                ) -> "cell_runner.CellResult":
    """The arm config as it stands (library defaults, control features) on the given pre-window origins"""
    context = base_context(community_id, target, arm, rule, spec, inputs, tier, n_threads, device, model_config)
    _require_per_origin_refit(context)
    origins = _require_aware(origins)
    result = cell_runner.run_cell(with_origins(context, origins))
    result.cost["model_config"] = copy.deepcopy(context.model_config)
    return result


def tuning_end_iso(rule: dict) -> str:
    """The rule's tuning end as ISO 8601 text: local midnight of `tuning_end_local` with its UTC offset."""
    cut = pd.Timestamp(rule["tuning_end_local"]).tz_localize(rule["timezone"])
    return cut.isoformat()


def _default_cell_id(community_id: int, target: str, arm: str, rule: dict, tier: str) -> str:
    return Cell(community_id, target, arm, tier, rule["training_window"], int(rule["model_seed"]),
                NORMALISATION_RAW).cell_id


def default_cell_path(cells_dir, community_id: int, target: str, arm: str, rule: dict, tier: str = ANALYSIS_TIER
                      ) -> pathlib.Path:
    """`<cells_dir>/<cell_id>.parquet` of the default-row cell (rule window and model seed, raw normalisation)."""
    return pathlib.Path(cells_dir) / f"{_default_cell_id(community_id, target, arm, rule, tier)}.parquet"


def write_default_row_cell(root, community_id: int, target: str, arm: str, rule: dict, spec: dict,
                           result: "cell_runner.CellResult", tier: str, inputs: TuningInputs) -> pathlib.Path:
    """`<root>/<tier>/<cell_id>.parquet` plus sidecar and `run_environment.json`; the cost record names the
    candidate, the cut and the input hashes"""
    cell = Cell(community_id, target, arm, tier, rule["training_window"], int(rule["model_seed"]), NORMALISATION_RAW)
    cost = {**result.cost, "candidate": "default", "tuning_end": tuning_end_iso(rule),
            "input_sha256": dict(inputs.input_sha256)}
    level = all_window_levels(spec).get(cell.window) or parse_window_level(cell.window)
    origins = result.predictions["origin"].dropna().unique() if len(result.predictions) else []
    first = str(pd.Timestamp(min(origins)).tz_convert(rule["timezone"]).date()) if len(origins) else "none"
    last = str(pd.Timestamp(max(origins)).tz_convert(rule["timezone"]).date()) if len(origins) else "none"
    cell_hash = spec_hash(spec, cell, json.dumps(cost.get("model_config"), sort_keys=True), first, last, level)
    path = write_cell(root, cell, result.predictions, cost, result.skipped_counts(), cell_hash, result.skipped,
                      directory_hash=tier)
    write_run_environment(root, tier, extra=dict(candidate="default", tuning_end=tuning_end_iso(rule)))
    return path


def _source_tree(revision: str) -> str | None:
    try:
        completed = subprocess.run(["git", "-C", str(pathlib.Path(__file__).resolve().parent), "rev-parse",
                                    f"{revision}:src"], capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return None
    return completed.stdout.strip() or None


def assert_default_row_source(path, code: dict | None) -> None:
    """Raises unless the default row at `path` was written by a commit whose `src/` tree equals that of HEAD"""
    commit = (code or {}).get("git_commit")
    if not commit:
        raise ValueError(f"default row {path} carries no git commit; recompute it")
    written, current = _source_tree(commit), _source_tree("HEAD")
    if written is None or current is None:
        raise ValueError(f"default row {path}: src tree of commit {commit} or of HEAD is not resolvable")
    if written != current:
        raise ValueError(f"default row {path} was written by commit {commit[:12]} whose src tree {written[:12]} "
                         f"differs from HEAD's {current[:12]}; recompute the default rows at this commit")


def default_objective(cells_dir, community_id: int, target: str, arm: str, origins, rule: dict,
                      tier: str = ANALYSIS_TIER) -> float:
    """Objective of the default row on `origins`; a missing cell, a missing origin or a failed origin raises"""
    path = default_cell_path(cells_dir, community_id, target, arm, rule, tier)
    if not path.is_file():
        raise FileNotFoundError(f"default row {path} is not on disk; run the default rows first")
    frame, info = read_cell(path)
    assert_default_row_source(path, info.get("code"))
    wanted = _require_aware(origins).tz_convert("UTC")
    missing = wanted.difference(pd.DatetimeIndex(frame["origin"].unique()))
    if len(missing):
        raise ValueError(f"{path}: {len(missing)} of the requested origins are not in the default row, "
                         f"first {missing[0]}")
    rows = frame[frame["origin"].isin(wanted)]
    if rows["failed"].astype(bool).any():
        raise ValueError(f"{path}: the default row has failed origins among the requested ones; no substitute "
                         "value is used, fix the cause and recompute")
    return objective_value(rows)


def default_identity_report(default_dir, grid_dir, communities, arms, targets, tiers, date_range, *, rule: dict
                            ) -> pd.DataFrame:
    """Per (cell, origin) `np.array_equal` of the predictions of the default rows and the in-window cells of the
    grid, on the origins both hold inside `date_range`; an origin in one table only is listed, not compared."""
    first_day, last_day = (pd.Timestamp(day) for day in date_range)
    records = []
    for community_id in communities:
        for arm in arms:
            for target in targets:
                for tier in tiers:
                    cell_id = _default_cell_id(community_id, target, arm, rule, tier)
                    tables = []
                    for directory in (default_dir, grid_dir):
                        path = pathlib.Path(directory) / f"{cell_id}.parquet"
                        if not path.is_file():
                            raise FileNotFoundError(f"{path} is missing")
                        tables.append(read_cell(path)[0])
                    records += _compare_cell(cell_id, community_id, target, arm, tier, tables, first_day, last_day,
                                             rule["timezone"])
    report = pd.DataFrame(records, columns=["cell_id", "community_id", "target", "arm", "tier", "origin", "compared",
                                            "identical", "max_abs_diff"])
    report.attrs["n_origins_not_compared"] = int((~report["compared"]).sum())
    return report


def _compare_cell(cell_id, community_id, target, arm, tier, tables, first_day, last_day, timezone) -> list[dict]:
    by_origin = []
    for table in tables:
        local_day = table["origin"].dt.tz_convert(timezone).dt.tz_localize(None).dt.normalize()
        kept = table[(local_day >= first_day) & (local_day <= last_day)]
        by_origin.append({origin: rows.sort_values("lead_hour")["prediction"].to_numpy(float)
                          for origin, rows in kept.groupby("origin")})
    left, right = by_origin
    records = []
    for origin in sorted(set(left) | set(right)):
        base = dict(cell_id=cell_id, community_id=community_id, target=target, arm=arm, tier=tier, origin=origin)
        if origin not in left or origin not in right or len(left[origin]) != len(right[origin]):
            records.append(dict(base, compared=False, identical=False, max_abs_diff=float("nan")))
            continue
        a, b = left[origin], right[origin]
        mismatch = np.isnan(a) != np.isnan(b)
        difference = np.where(mismatch, np.inf, np.abs(np.nan_to_num(a) - np.nan_to_num(b)))
        records.append(dict(base, compared=True, identical=bool(np.array_equal(a, b, equal_nan=True)),
                            max_abs_diff=float(difference.max())))
    return records


def default_identity_gate(report: pd.DataFrame) -> bool:
    """True if at least one origin was compared and every compared origin is identical."""
    compared = report[report["compared"]]
    return bool(len(compared) > 0 and compared["identical"].all())


def _single_measured(trials: list[dict], key: str, marker: str, label: str) -> str | None:
    values = {trial[key] for trial in trials} - {marker}
    if len(values) > 1:
        raise ValueError(f"the study measured several {label} {sorted(values)}; they are never mixed")
    return next(iter(values)) if values else None


def _isoformat_sorted(origins: pd.DatetimeIndex) -> list[str]:
    return [origin.isoformat() for origin in origins.sort_values()]


def _interrupted_numbers(study) -> set:
    return set(study.user_attrs.get(INTERRUPTED_ATTRIBUTE, []))


def _intended_params(trial) -> dict:
    """The parameters of a trial, also of an enqueued one that has not suggested them yet"""
    return dict(trial.system_attrs.get("fixed_params") or trial.params)


def _mark_running_trials_interrupted(study, expected_keys: set) -> None:
    """A RUNNING trial belongs to a killed process (we hold the ownership). Its number goes into the study's
    interrupted list first, its params are re-enqueued once, then it is finished as FAIL; each step is safe to
    repeat after a kill in between. Only a complete parameter set is enqueued again: a trial killed between `ask` and
    its last `suggest` has drawn part of the keys, the rest would be drawn by a sampler in another state. Not
    enqueuing it leaves the next `ask` to the same per-trial seed, which draws what the killed trial would have."""
    for running in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.set_user_attr(INTERRUPTED_ATTRIBUTE, sorted(_interrupted_numbers(study) | {running.number}))
        already = any(trial.user_attrs.get("rerun_of") == running.number
                      for trial in study.get_trials(deepcopy=False))
        intended = _intended_params(running)
        if set(intended) == expected_keys and expected_keys and not already:
            study.enqueue_trial(intended, user_attrs={"rerun_of": running.number})
        study.tell(running.number, state=TrialState.FAIL)


def _ensure_fs_subsets_enqueued(study, pool) -> None:
    present = {tuple(sorted(_intended_params(trial).items())) for trial in study.get_trials(deepcopy=False)}
    for subset in fs_subsets(pool):
        if tuple(sorted(subset.items())) not in present:
            study.enqueue_trial(subset)


def _seed_index(study) -> int:
    interrupted = _interrupted_numbers(study)
    return sum(1 for trial in study.get_trials(deepcopy=False)
               if trial.number not in interrupted and trial.state != TrialState.WAITING)


def _budget_used(study) -> int:
    interrupted = _interrupted_numbers(study)
    return sum(1 for trial in study.get_trials(deepcopy=False)
               if trial.number not in interrupted and trial.state in (TrialState.COMPLETE, TrialState.FAIL))


def _open_storage(journal_path, timeout_s: float) -> JournalStorage:
    return JournalStorage(JournalFileBackend(str(journal_path), lock_obj=TimeoutSymlinkLock(journal_path, timeout_s)))


def _validate_fs_record(fs_record: dict, community_id, arm, target, search_origins, fixed_features, default_objective_):
    for key, expected in (("community_id", community_id), ("arm", arm), ("target", target), ("stage", FS_STAGE)):
        if fs_record[key] != expected:
            raise ValueError(f"fs record {key} is {fs_record[key]!r}, the hp study needs {expected!r}")
    if fs_record["search_origins"] != _isoformat_sorted(search_origins):
        raise ValueError("search_origins of the hp study differ from those of its fs record; the default candidate "
                         "would be scored on other origins")
    winner = fs_record["winner"]
    if list(fixed_features) != list(winner["x_features"]):
        raise ValueError("fixed_features differ from the fs record's winner features")
    if default_objective_ != winner["objective"]:
        raise ValueError(f"default objective {default_objective_} differs from the fs record winner's "
                         f"objective {winner['objective']}")


def _study_pins(space, base_config, context, cache, record, range_finding, fs_record, fixed_features,
                default_objective_, window_search=None) -> dict:
    """What a resume must find unchanged besides the commit; stored as one study attribute at the creation"""
    pins = dict(
        rule_sha256=record.rule_sha256 if record is not None else None, space_sha256=space.space_sha256,
        space_section=space.section, base_config_sha256=canonical_sha256(base_config),
        input_sha256=cache.input_sha256, tier=context.cell.tier, n_threads=int(context.n_threads),
        range_finding=None if range_finding is None else dict(tree_fit=range_finding.tree_fit,
                                                              stages=list(range_finding.stages)),
        fs_record_commit=fs_record["git_commit"] if fs_record is not None else None,
        fixed_features=None if fixed_features is None else list(fixed_features),
        default_objective=float(default_objective_))
    if window_search is not None:
        pins["window_search"] = dataclasses.asdict(window_search)
    return json.loads(json.dumps(pins))


def _check_pins(stored, pins: dict, name: str) -> None:
    if not isinstance(stored, dict):
        raise ValueError(f"{name}: the journal carries no pins, so a resume cannot show it computes the same thing")
    differing = [key for key in {*pins, "window_search"} if stored.get(key) != pins.get(key)]
    if differing:
        raise ValueError(f"{name}: pinned {', '.join(differing)} differ from what the study was created with; a "
                         "resume computes the same thing, anything else starts a new study")


def _check_fs_record_origin(fs_record: dict, commit: str, record) -> None:
    if fs_record["git_commit"] != commit:
        raise ValueError(f"the fs record was written at commit {fs_record['git_commit']}, the code is at {commit}")
    if record is not None and fs_record["rule_sha256"] != record.rule_sha256:
        raise ValueError(f"the fs record carries rule_sha256 {fs_record['rule_sha256']}, "
                         f"this study {record.rule_sha256}")


def _validate_arguments(stage, space, expected_device, n_trials, search_origins, fixed_features, default_objective_,
                        default_candidate_source, fs_record, community_id, arm, target, context):
    if stage not in (FS_STAGE, HP_STAGE):
        raise ValueError(f"stage {stage!r} not in ('fs', 'hp')")
    if expected_device != space.expected_device:
        raise ValueError(f"expected_device {expected_device!r} differs from the search space's "
                         f"{space.expected_device!r}")
    if int(n_trials) < 1:
        raise ValueError(f"n_trials must be at least 1, got {n_trials}")
    _require_per_origin_refit(context)
    if not isinstance(default_objective_, (int, float)) or not math.isfinite(default_objective_):
        raise ValueError(f"the default objective must be a finite number, got {default_objective_!r}: a missing or "
                         "failed default row blocks the study")
    if len(search_origins) == 0:
        raise ValueError("no search origins")
    if search_origins.has_duplicates:
        raise ValueError("search_origins contain duplicates; they must be unique")
    if stage == FS_STAGE:
        if fixed_features is not None:
            raise ValueError("an fs study has fixed_features None")
        if int(n_trials) != 2 ** len(space.stage1_pool):
            raise ValueError(f"an fs study enumerates the pool: n_trials must be 2 ** {len(space.stage1_pool)} = "
                             f"{2 ** len(space.stage1_pool)}, got {n_trials}")
        return
    if fixed_features is None:
        raise ValueError("an hp study needs fixed_features (its fs winner or the control)")
    if default_candidate_source not in _DEFAULT_SOURCES:
        raise ValueError(f"default_candidate_source must be one of {_DEFAULT_SOURCES}, "
                         f"got {default_candidate_source!r}")
    if fs_record is not None:
        _validate_fs_record(fs_record, community_id, arm, target, search_origins, fixed_features, default_objective_)


def _winner(trials, default_objective_, default_source, features, space, stage, default_window):
    """An hp trial's `params` are the sampled keys plus the space's `fixed` keys: the fixed ones decide the fitted
    configuration too (catboost `bootstrap_type` for `bagging_temperature`), so the tuned cell needs them. An fs
    winner carries features and no parameters. `window` is the sampled training window of the winning trial, the
    study's own window (`default_window`) for a default winner and an fs study; it is never a model parameter."""
    best_trial = None
    for trial in trials:
        if trial["state"] == "COMPLETE" and (best_trial is None or trial["objective"] < best_trial["objective"]):
            best_trial = trial
    if best_trial is None or not best_trial["objective"] < default_objective_:
        return dict(source=default_source, trial_number=None, params={}, x_features=list(features(None)),
                    objective=default_objective_, default_objective=default_objective_, window=default_window)
    raw = dict(best_trial["params"])
    window = raw.pop(WINDOW_PARAMETER, default_window)
    params = {} if stage == FS_STAGE else {**space.fixed, **resolve_parameters(space, raw)}
    return dict(source="trial", trial_number=best_trial["number"], params=params,
                x_features=list(features(raw)), objective=best_trial["objective"],
                default_objective=default_objective_, window=window)


def _trial_records(study) -> list[dict]:
    interrupted = _interrupted_numbers(study)
    records = []
    for trial in study.get_trials(deepcopy=False):
        if trial.number in interrupted or trial.state not in (TrialState.COMPLETE, TrialState.FAIL):
            continue
        attributes = trial.user_attrs
        records.append(dict(
            number=trial.number, params=dict(trial.params),
            objective=float(trial.value) if trial.state == TrialState.COMPLETE else None, state=trial.state.name,
            n_failed_origins=int(attributes["n_failed_origins"]), device=attributes["device"],
            fit_seconds=float(attributes["fit_seconds"]), predict_seconds=float(attributes["predict_seconds"]),
            staged_objectives=attributes.get("staged_objectives"), model_class=attributes["model_class"],
            sampler_seed=int(attributes["sampler_seed"]),
            **{key: attributes[key] for key in _CONTEXT_LOG_ATTRIBUTES if key in attributes}))
    return records


def run_study(community_id: int, target: str, arm: str, stage: str, space: SearchSpace, base_config: dict,
              context: "cell_runner.CellContext", search_origins, n_trials: int, sampler_seed: int, journal_path,
              cache: OriginCache, expected_device: str, default_objective: float, fixed_features=None,
              stop_event=None, *, spec: dict, default_source_sha256: str, replicate: int = 1,
              default_candidate_source: str | None = None, fs_record: dict | None = None, smoke: bool = False,
              record: RecordTarget | None = None, ownership_timeout_s: float = 60,
              range_finding: RangeFindingSettings | None = None,
              window_search: WindowSearch | None = None) -> StudyOutcome:
    """One Optuna study over `search_origins`, resumable from its journal.

    Order matters: validate, check the code state, take the ownership of the journal, repair its tail, only then
    open the storage. A resume refuses a changed pin (`_study_pins`); the rule hash is pinned only with a `record`,
    which carries it. An hp study with an `fs_record` needs the record from this commit and this rule. Resume
    fix-ups mark killed trials interrupted. `n_trials` counts COMPLETE and FAIL trials
    without the interrupted ones.

    Args:
        search_origins: tz-aware origins (local midnights); sorted here and pinned in the journal.
        default_objective: objective of the default row on `search_origins` (MAE in kWh per hour, lead hours 24-71).
        journal_path: Optuna journal file of this study; `<journal>.owner` and `<journal>.lock` sit next to it.
        stop_event: event that `install_stop_handler` sets; when set, the study stops between origins.
        smoke: allows a dirty tree and an untagged commit.
        record: where and with which tuning end, rule hash and input hashes the study record is written; None
            writes no record.

    Returns:
        The `StudyOutcome` (trials, winner, counters, provenance).

    Raises:
        ValueError: invalid arguments, unknown commit, dirty tree or untagged commit without `smoke`, a cache of
            another commit, or a resume whose seed, origins or pins differ.
        StudyCommitMismatch: the journal was started at another commit.
        DeviceMismatch: a trial was fitted on another device than `expected_device`.
        StudyInterrupted: `stop_event` was set.
    """
    search_origins = _require_aware(search_origins).sort_values()
    default_objective_ = default_objective
    _validate_arguments(stage, space, expected_device, n_trials, search_origins, fixed_features,
                        default_objective_, default_candidate_source, fs_record, community_id, arm, target, context)
    state = current_code_state()
    commit, dirty, tag = state["git_commit"], state["git_dirty"], git_tag_of_head()
    if not commit:
        raise ValueError("the git commit of the code is unknown, a study cannot be pinned")
    if dirty is not False and not smoke:
        raise ValueError(f"the working tree is dirty (git_dirty={dirty}), so the commit does not identify the "
                         "code; commit first or run with --smoke")
    if tag is None and not smoke:
        raise ValueError("the commit carries no tag; a study is pinned to a tagged commit (--smoke allows none)")
    if cache.directory.name != commit[:12]:
        raise ValueError(f"the origin cache belongs to commit {cache.directory.name}, the code is at {commit[:12]}")
    if fs_record is not None:
        _check_fs_record_origin(fs_record, commit, record)
    if window_search is not None and stage == FS_STAGE:
        raise ValueError("an fs study runs at the study's own window; the window is searched in the hp stage")
    pins = _study_pins(space, base_config, context, cache, record, range_finding, fs_record, fixed_features,
                       default_objective_, window_search)
    default_source = "default" if stage == FS_STAGE else default_candidate_source
    name = study_name(arm, target, stage, community_id, replicate)
    journal_path = pathlib.Path(journal_path)
    control_features = list(base_config["x_features"])
    origins_iso = _isoformat_sorted(search_origins)
    n_trials = int(n_trials)

    with acquire_study_ownership(journal_path, ownership_timeout_s) as ownership:
        repair = repair_journal_tail(journal_path)
        storage = _open_storage(journal_path, ownership_timeout_s)
        names = optuna.study.get_all_study_names(storage)
        if names and names != [name]:
            raise ValueError(f"{journal_path} holds the studies {names}, expected only '{name}'")
        study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True, direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=trial_seed(sampler_seed, 0)))
        attributes = study.user_attrs
        fresh = "git_commit" not in attributes
        created_tag = tag
        tail_repairs = list(attributes.get("journal_tail_repairs", [])) + ([repair] if repair else [])
        if fresh:
            study.set_user_attr("sampler_seed", int(sampler_seed))
            study.set_user_attr("search_origins", origins_iso)
            study.set_user_attr("n_resumes", 0)
            study.set_user_attr("git_tag", tag)
            study.set_user_attr("pins", pins)
            study.set_user_attr("git_commit", commit)
        else:
            if attributes["git_commit"] != commit:
                raise StudyCommitMismatch(f"{journal_path} was started at commit {attributes['git_commit']}, the "
                                          f"code is at {commit}; a result-changing change starts a new study")
            created_tag = attributes.get("git_tag")
            if created_tag != tag:
                LOGGER.warning("%s: started under tag %s, resumed under %s at the same commit; the record keeps %s",
                               name, created_tag, tag, created_tag)
            if attributes["sampler_seed"] != int(sampler_seed):
                raise ValueError(f"sampler_seed {sampler_seed} differs from the study's {attributes['sampler_seed']}")
            if attributes["search_origins"] != origins_iso:
                raise ValueError("search_origins differ from those the study was started with")
            _check_pins(attributes.get("pins"), pins, name)
            study.set_user_attr("n_resumes", int(attributes["n_resumes"]) + 1)
        study.set_user_attr("journal_tail_repairs", tail_repairs)
        study.set_user_attr("n_stale_locks_removed",
                            int(study.user_attrs.get("n_stale_locks_removed", 0)) + ownership.n_stale_locks_removed)
        expected_keys = ({f"{_FS_FLAG_PREFIX}{feature}" for feature in space.stage1_pool} if stage == FS_STAGE
                         else _raw_parameter_names(space) | ({WINDOW_PARAMETER} if window_search else set()))
        _mark_running_trials_interrupted(study, expected_keys)
        if stage == FS_STAGE:
            _ensure_fs_subsets_enqueued(study, space.stage1_pool)

        try:
            _run_trials(study, stage, space, base_config, control_features, fixed_features, context, spec,
                        search_origins, n_trials, sampler_seed, cache, expected_device, stop_event, range_finding,
                        window_search)
        except StudyInterrupted as error:
            error.study_name = name
            raise
        outcome = _outcome(
            study, name, stage, arm, target, community_id, replicate, space, base_config, context, control_features,
            fixed_features, default_objective_, default_source, default_source_sha256, origins_iso, sampler_seed,
            commit, dirty, created_tag)
    if record is not None:
        outcome.write_record(record)
    return outcome


def _run_trials(study, stage, space, base_config, control_features, fixed_features, context, spec, search_origins,
                n_trials, sampler_seed, cache, expected_device, stop_event, range_finding,
                window_search=None) -> None:
    consecutive_discards = 0
    while _budget_used(study) < n_trials:
        _stop_if_requested(stop_event)
        seed = trial_seed(sampler_seed, _seed_index(study))
        study.sampler = optuna.samplers.TPESampler(seed=seed)
        trial = study.ask()
        trial.set_user_attr("sampler_seed", seed)
        raw = suggest(trial, space, stage)
        sampled = raw if stage == FS_STAGE else resolve_parameters(space, raw)
        window = trial.suggest_categorical(WINDOW_PARAMETER, list(window_search.levels)) if window_search else None
        sampled_trees = None
        if stage == FS_STAGE:
            resolved = dict(x_features=features_for_flags(control_features, space.stage1_pool, sampled),
                            model_params={})
        else:
            fitted = {**space.fixed, **sampled}
            if range_finding is not None and space.tree_param in sampled:
                sampled_trees = int(sampled[space.tree_param])
                if sampled_trees > range_finding.tree_fit:
                    raise ValueError(f"trial {trial.number}: sampled {space.tree_param} {sampled_trees} exceeds the "
                                     f"range-finding tree_fit {range_finding.tree_fit}")
                fitted[space.tree_param] = range_finding.tree_fit
            resolved = dict(x_features=list(fixed_features), model_params=fitted)
        trial_base = context
        if window is not None:
            trial_base = context_for_window(context, window, spec)
            reason = _invalid_window_pair(window_search, trial_base, base_config, fitted)
            if reason is not None:
                trial.set_user_attr("invalid_reason", reason)
                study.tell(trial, state=TrialState.PRUNED)
                consecutive_discards += 1
                if consecutive_discards >= _MAX_CONSECUTIVE_DISCARDS:
                    raise ValueError(f"no valid (window, context) pair: {consecutive_discards} trials in a row "
                                     f"were discarded, last: {reason}")
                continue
            consecutive_discards = 0
        trial_context = context_for_config(trial_base, apply_tuned_parameters(base_config, resolved), spec)
        key = cache_params_key(trial_context, sampled_trees)
        try:
            if range_finding is None:
                result = evaluate_config(trial_context, search_origins, cache, key, stop_event)
            else:
                result = evaluate_config_staged(trial_context, search_origins, cache, key, range_finding,
                                                stop_event, sampled_trees)
        finally:
            cache.release(key)
        if result.devices and set(result.devices) != {expected_device}:
            raise DeviceMismatch(f"trial {trial.number} fitted on {result.devices}, the search space expects "
                                 f"'{expected_device}'; the study aborts, nothing is recorded")
        objective = objective_value(result.predictions)
        trial.set_user_attr("n_failed_origins", result.n_failed)
        trial.set_user_attr("device", result.devices[0] if result.devices else UNMEASURED_DEVICE)
        trial.set_user_attr("model_class", result.model_classes[0] if result.model_classes else UNMEASURED_MODEL_CLASS)
        trial.set_user_attr("fit_seconds", result.fit_seconds)
        trial.set_user_attr("predict_seconds", result.predict_seconds)
        if window_search is not None and window_search.context_parameter is not None:
            configured = int(trial_context.model_config["model_params"][window_search.context_parameter])
            share = context_mismatch_share(result.effective_context_lengths, configured)
            trial.set_user_attr("configured_context_length", configured)
            trial.set_user_attr("effective_context_lengths", result.effective_context_lengths)
            trial.set_user_attr("context_mismatch_share", share)
            LOGGER.info("trial %d: effective %s per origin, share differing from the configured %d h: %s "
                        "(target 0)", trial.number, window_search.context_parameter, configured, share)
        if result.staged_frames is not None:
            trial.set_user_attr("staged_objectives", {str(stage_trees): objective_value(frame)
                                                      for stage_trees, frame in result.staged_frames.items()
                                                      if stage_trees in range_finding.stages}
                                if result.n_failed == 0 else None)
        if result.n_failed:
            study.tell(trial, state=TrialState.FAIL)
        elif not math.isfinite(objective):
            raise ValueError(f"trial {trial.number}: objective {objective} with no failed origin")
        else:
            study.tell(trial, objective)


def _invalid_window_pair(window_search: WindowSearch, trial_base, base_config: dict, fitted: dict) -> str | None:
    name = window_search.context_parameter
    if name is None:
        return None
    context_hours = {**(base_config.get("model_params") or {}), **fitted}.get(name)
    if context_hours is None:
        raise ValueError(f"the context parameter '{name}' is neither in the base config nor sampled or fixed")
    return invalid_pair_reason(window_search, trial_base.window_hours, int(context_hours),
                               trial_base.horizon_hours)


def _study_mismatch_share(trials: list[dict]) -> float | None:
    mismatched = measured = 0
    for trial in trials:
        if "effective_context_lengths" not in trial:
            continue
        values = [value for value in trial["effective_context_lengths"].values() if value is not None]
        measured += len(values)
        mismatched += sum(int(value) != int(trial["configured_context_length"]) for value in values)
    return mismatched / measured if measured else None


def _outcome(study, name, stage, arm, target, community_id, replicate, space, base_config, context, control_features,
             fixed_features, default_objective_, default_source, default_source_sha256, origins_iso, sampler_seed,
             commit, dirty, tag) -> StudyOutcome:
    trials = _trial_records(study)

    def features_of(params):
        if params is None:
            return control_features if stage == FS_STAGE else list(fixed_features)
        if stage == FS_STAGE:
            return features_for_flags(control_features, space.stage1_pool, params)
        return list(fixed_features)

    winner = _winner(trials, default_objective_, default_source, features_of, space, stage, context.cell.window)
    device = _single_measured(trials, "device", UNMEASURED_DEVICE, "devices")
    model_class = _single_measured(trials, "model_class", UNMEASURED_MODEL_CLASS, "model classes")
    attributes = study.user_attrs
    public_trials = [{key: value for key, value in trial.items() if key not in ("model_class", "sampler_seed")}
                     for trial in trials]
    return StudyOutcome(
        study_name=name, stage=stage, arm=arm, target=target, community_id=community_id, replicate=replicate,
        device=device, model_class=model_class,
        seed=dict(sampler=int(sampler_seed), model=int(context.cell.seed),
                  per_trial={str(trial["number"]): trial["sampler_seed"] for trial in trials}),
        config=dict(space_sha256=space.space_sha256, space_section=space.section,
                    base_config_sha256=canonical_sha256(base_config)),
        search_origins=origins_iso,
        n_trials_completed=sum(trial["state"] == "COMPLETE" for trial in trials),
        n_trials_failed=sum(trial["state"] == "FAIL" for trial in trials),
        n_resumes=int(attributes["n_resumes"]), n_interrupted=len(_interrupted_numbers(study)),
        n_stale_locks_removed=int(attributes["n_stale_locks_removed"]),
        journal_tail_repairs=list(attributes["journal_tail_repairs"]), trials=public_trials,
        default_row=dict(objective=default_objective_, source_cells_sha256=default_source_sha256, failed=False),
        winner=winner, fixed_features=None if stage == FS_STAGE else list(fixed_features),
        peak_rss_mb=peak_rss_mb(), git_commit=commit,
        git_dirty=dirty is not False, git_tag=tag, context_mismatch_share=_study_mismatch_share(trials))
