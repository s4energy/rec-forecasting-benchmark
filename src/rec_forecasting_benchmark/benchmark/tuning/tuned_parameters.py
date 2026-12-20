"""Merge of a resolved tuning record into an arm's model config.

One function for the tuner and the grid, so a tuned cell is fitted with exactly the configuration its
study scored. A tuned record may replace the feature list and tuned hyperparameters; objective,
device, seed and threads belong to the benchmark and are never taken from a record.
"""

import copy
import pathlib
from typing import cast

import pandas as pd

from rec_forecasting_benchmark.benchmark.tuning import tuning_windows
from rec_forecasting_benchmark.benchmark.run.grid import (Cell, all_window_levels, arm_min_origin_date,
                                                          arm_tuned_parameters, level_hours, parse_window_level,
                                                          window_level_for)
from rec_forecasting_benchmark.benchmark.tuning.tuning_transfer import (check_window, read_transfer_record,
                                                                        window_levels_of)

PROTECTED_KEYS = frozenset({"objective", "loss_function", "device", "random_state", "seed", "random_seed",
                            "nthread", "n_jobs", "thread_count", "num_threads", "num_thread", "nthreads",
                            "device_type", "task_type", "devices", "gpu_id", "gpu_device_id", "gpu_platform_id",
                            "objective_type", "app", "application", "loss", "bagging_seed",
                            "bagging_fraction_seed", "data_random_seed", "data_seed", "feature_fraction_seed",
                            "extra_seed", "drop_seed", "predictor"})
STL_MARKER = "_stl"
SOURCE_LOCAL = "local"
SOURCE_TRANSFER_ALL = "transfer_all"
SOURCE_TRANSFER_LOCO = "transfer_loco"
DEFAULT_DONOR = "default"
ARM_OF_CONFIG_STEM = {"torch_patchtst": "patchtst"}


class TuningRecordMissing(FileNotFoundError):
    """The transfer record of a tuned arm is not on disk: the arm has no published record (LightGBM) or its tuning run
    has not written one yet"""


def assert_no_stl(x_features: list[str]) -> None:
    """Raises ValueError if a feature name contains the decomposition marker `_stl`."""
    offending = [name for name in x_features if STL_MARKER in name]
    if offending:
        raise ValueError(f"tuned arms refuse decomposed features ('{STL_MARKER}'): {offending}")


def apply_tuned_parameters(model_config: dict, resolved: dict) -> dict:
    """Deep copy of `model_config` with `resolved["x_features"]` (if present) and the keys of
    `resolved["model_params"]` replaced; raises on a protected key and on any `_stl` feature"""
    tuned_params = dict(resolved.get("model_params") or {})
    protected = sorted(set(tuned_params) & PROTECTED_KEYS)
    if protected:
        raise ValueError(f"tuned model_params may not set protected keys: {protected}")
    merged = copy.deepcopy(model_config)
    if resolved.get("x_features") is not None:
        merged["x_features"] = list(resolved["x_features"])
    assert_no_stl(list(merged.get("x_features") or []))
    merged["model_params"] = {**(merged.get("model_params") or {}), **copy.deepcopy(tuned_params)}
    return merged


def fit_window_level(spec: dict, cell: Cell, tuned: dict | None, grid_level: dict | None = None) -> dict:
    """The window level a cell is fitted on. The grid level for an untuned cell, for a tuned cell without a
    `window` and for a tuned window equal to the cell's slot (so their spec hash is that of the grid level);
    otherwise the level of the tuned window, resolved through the grid's levels first and `parse_window_level`
    second.

    `Cell.window` is the grid slot and keeps naming the cell; only the fit follows the tuned window. The level
    decides the fit rows and, through `CellContext.window_hours`, which origins are admitted
    (`cell_runner.build_origin_inputs`), so that is the single place to change to admit at the grid window."""
    grid_level = grid_level or window_level_for(spec, cell.window)
    tuned_window = (tuned or {}).get("tuned_parameters", {}).get("window")
    if tuned_window is None or tuned_window == grid_level["label"]:
        return grid_level
    level = all_window_levels(spec).get(tuned_window) or parse_window_level(tuned_window)
    hours = level_hours(level, cell.target)
    if hours is None or hours % 168:
        raise ValueError(f"{cell.cell_id}: tuned training window {tuned_window!r} must be a whole number of weeks")
    return level


def tuned_record_path(arm_spec: dict, target: str) -> pathlib.Path:
    """Path of the arm's transfer record, its `tuned_parameters.record` template with `{target}` filled in."""
    return pathlib.Path(arm_spec["tuned_parameters"]["record"].format(target=target))


def _study_trial_count(record: dict, donor: str, stage: str) -> int:
    return 0 if donor == DEFAULT_DONOR else int(record["n_trials"]["local"][donor][stage])


def resolve_tuned_parameters(arm_spec: dict, community_id: int, target: str, rule: dict) -> dict:
    """The parameters one cell of a tuned arm is fitted with, read from its transfer record.

    `local` arms take theta_c of the community; `transfer` arms take theta_T(-c) of the leave-one-out
    donor for a tuning community and the one theta_T for every other community. The stage selects the
    (F*, default HP) entry (`fs`) or the (F*, H*) entry (`hp`). The rule's transfer list is read for the
    cell's target (flat or per-target form).

    Args:
        arm_spec: the grid's arm entry; `tuned_parameters` holds `record` (path template with `{target}`),
            `stage` (`fs` or `hp`) and `source` (`local` or `transfer`).
        community_id: matched by number against the record's tuning communities (`community_id` n = paper Cnn).
        rule: the parsed tuning rule (`tuning_windows.load_rule`).

    Returns:
        `tuned_parameters` (the record entry: `x_features`, `model_params`, `window`) plus the provenance the cell
        carries: `tuning_source`, `tuning_record`, `tuning_record_sha256`, `tuning_end`, `transfer_label`,
        `n_trials` and `donor` (the leave-one-out donor for a tuning community under `transfer`, the global
        donor for any other transfer cell, None under `local`).

    Raises:
        TuningRecordMissing: the record is not on disk.
        ValueError: the record is of another arm or target, a `local` cell's community has no local entry, a
            community is neither a tuning community of the record nor a transfer community of the rule, or the
            tuned window is not one of the rule's levels.
    """
    declared = arm_spec["tuned_parameters"]
    stage, source = declared["stage"], declared["source"]
    path = tuned_record_path(arm_spec, target)
    if not path.is_file():
        raise TuningRecordMissing(f"transfer record {path} not found")
    sha256 = tuning_windows.file_sha256(path)
    record = read_transfer_record(path, expected_sha256=sha256)
    tuned_arm = ARM_OF_CONFIG_STEM.get(arm_spec["config_stem"], arm_spec["config_stem"])
    if record["arm"] != tuned_arm or record["target"] != target:
        raise ValueError(f"{path}: record is of arm '{record['arm']}' and target '{record['target']}', the cell "
                         f"needs arm '{tuned_arm}' and target '{target}'")
    levels = window_levels_of(rule, record["arm"])
    key = str(community_id)
    if source == "local":
        if key not in record["local"]:
            raise ValueError(f"{path}: no local parameters for community {community_id}, "
                             f"tuned communities {sorted(record['local'])}")
        resolved, tuning_source, donor = record["local"][key][stage], SOURCE_LOCAL, None
        n_trials = int(record["n_trials"]["local"][key][stage])
    elif key in record["loco"]:
        entry = record["loco"][key]
        resolved, tuning_source, donor = entry[stage], SOURCE_TRANSFER_LOCO, entry["donor"]
        n_trials = _study_trial_count(record, entry["donor"], stage)
    else:
        if community_id not in tuning_windows.transfer_communities_of(rule, target):
            raise ValueError(f"{path}: community {community_id} is neither a tuning community of the record nor a "
                             f"{target} transfer community of the rule")
        resolved, tuning_source, donor = record["transfer"][stage], SOURCE_TRANSFER_ALL, record["donor"]
        n_trials = int(record["n_trials"]["donor"][stage])
    if levels is not None:
        check_window(resolved.get("window"), levels, f"{path} (community {community_id}, stage {stage})")
    return dict(tuned_parameters=copy.deepcopy(resolved), tuning_source=tuning_source, tuning_record=str(path),
                tuning_record_sha256=sha256, tuning_end=record["tuning_end"], transfer_label=record["label"][stage],
                n_trials=n_trials, donor=donor)


def check_tuning_end(tuned: dict, min_origin_date: str | None, rule: dict) -> None:
    """The record was cut at the rule file's tuning end, and that instant is not after the arm's first
    origin (local midnight). Both sides are compared as tz-aware instants, never as text."""
    record_end = cast(pd.Timestamp, pd.Timestamp(tuned["tuning_end"]))
    rule_end = tuning_windows.tuning_end_utc(rule["tuning_end_local"], rule["timezone"])
    if record_end != rule_end:
        raise ValueError(f"{tuned['tuning_record']}: tuning_end {tuned['tuning_end']} differs from the rule file's "
                         f"{rule['tuning_end_local']} {rule['timezone']} ({rule_end.isoformat()})")
    if min_origin_date is None:
        raise ValueError(f"{tuned['tuning_record']}: the arm has no min_origin_date, so the tuning end cannot be "
                         "shown to precede its first origin")
    first_origin = pd.Timestamp(min_origin_date).tz_localize(rule["timezone"])
    if record_end > first_origin:
        raise ValueError(f"{tuned['tuning_record']}: tuning_end {tuned['tuning_end']} is later than the arm's "
                         f"min_origin_date {min_origin_date}")


def prepare_tuned_cell(spec: dict, cell: Cell, model_config: dict, rule: dict | None) -> tuple[dict, dict | None]:
    """(config to fit, tuned resolution) of a cell; an untuned arm gets its config object back and None.
    A tuned arm gets a deep copy, so the grid's shared arm config is never touched."""
    arm_spec = spec["arms"][cell.arm]
    if arm_tuned_parameters(spec, cell.arm) is None:
        return model_config, None
    if rule is None:
        raise ValueError(f"{cell.cell_id}: a tuned arm needs the tuning rule file for the tuning end check")
    if spec["timezone"] != rule["timezone"]:
        raise ValueError(f"{cell.cell_id}: the grid's timezone {spec['timezone']!r} differs from the rule file's "
                         f"{rule['timezone']!r}, the cells' first origins and the tuning end would not be the "
                         "same instants")
    tuned = resolve_tuned_parameters(arm_spec, cell.community_id, cell.target, rule)
    check_tuning_end(tuned, arm_min_origin_date(spec, cell.arm), rule)
    return apply_tuned_parameters(model_config, tuned["tuned_parameters"]), tuned


def preflight_tuned_cells(spec: dict, cells: list[Cell], config_of, rule: dict | None
                          ) -> tuple[dict[str, tuple[dict, dict | None]], set[str]]:
    """Resolve and check every cell of a tuned arm before the first fit, so a record that the rule or the
    arm refuses ends the run before any cell is fitted.

    `config_of(cell)` returns the arm config of the cell or None when it is not on disk (such a cell is not
    prepared). Returns ({cell_id: (config to fit, tuned resolution)}, ids of cells whose record is absent);
    an absent record is the only error that does not raise here."""
    prepared, record_missing = {}, set()
    for cell in cells:
        model_config = config_of(cell)
        if model_config is None:
            continue
        try:
            prepared[cell.cell_id] = prepare_tuned_cell(spec, cell, model_config, rule)
        except TuningRecordMissing:
            record_missing.add(cell.cell_id)
    return prepared, record_missing


def tuning_cost_entries(tuned: dict) -> dict:
    """The cost-record keys of `persistence.TUNING_COST_KEYS` for a tuned cell"""
    return dict(n_trials=tuned["n_trials"], tuning_source=tuned["tuning_source"],
                tuned_parameters=copy.deepcopy(tuned["tuned_parameters"]), tuning_record=tuned["tuning_record"],
                tuning_record_sha256=tuned["tuning_record_sha256"], tuning_end=tuned["tuning_end"],
                transfer_label=tuned["transfer_label"])
