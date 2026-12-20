"""Read-outs of the tuning pilot: range-finding edge check and tree cap (measurement a), held-out gap per trial
count and the budget rule (b), thinning comparison (c; the decision on spread vs all, the "last" variant scored and
reported without a decision of its own).

Everything here reads study records (`tuning_record`, schema `tuning_record.RECORD_SCHEMA`) and, for the held-out
scoring, goes through the tuner's own path (`tuning.evaluate_config`, `tuning.objective_value`, so
`scoring.prepare_predictions`).
No metric is defined here. All reading rules are conventions chosen for this study, not taken from a published source.

A checkpoint t is the first t trials of a record in number order that count against the budget (COMPLETE and FAIL, as
`tuning._budget_used`; interrupted and window-discarded trials are not in a record); only COMPLETE trials can be
the best-so-far. Without a FAIL trial this is the first t completed trials.
"""

import json
import logging
import math
import pathlib

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.tuning import tuning
from rec_forecasting_benchmark.benchmark.tuning.tuned_parameters import apply_tuned_parameters
from rec_forecasting_benchmark.benchmark.tuning.tuning_record import read_tuning_record
from rec_forecasting_benchmark.benchmark.tuning.tuning_windows import (blocks_for_b, pilot_holdout_split,
                                                                       validation_origin_split)

LOGGER = logging.getLogger("benchmark.tuning.tuning_pilot")
PILOT_NEVER_ORIGIN_LOCAL = "2025-06-03"
DEFAULT_CANDIDATE = "default"
MAJORITY_SHARE = 0.5


class HoldoutRefused(ValueError):
    """The hold-out guard refused a record; the only error a read-out may turn into a listed skipped unit"""


def read_study_records(studies_dir, arms=None) -> list[dict]:
    """Every `study_*.json` of a label directory's `studies/`, validated; hp stage only, optionally some arms"""
    paths = sorted(pathlib.Path(studies_dir).glob("study_*.json"))
    if not paths:
        raise FileNotFoundError(f"no study_*.json under {studies_dir}")
    records = [read_tuning_record(path) for path in paths]
    return [record for record in records if record["stage"] == tuning.HP_STAGE
            and (arms is None or record["arm"] in arms)]


def counted_trials(record: dict) -> list[dict]:
    """Trials that count against the budget, in number order"""
    return sorted((trial for trial in record["trials"] if trial["state"] in ("COMPLETE", "FAIL")),
                  key=lambda trial: trial["number"])


def best_trials(record: dict, k: int) -> list[dict]:
    """The k COMPLETE trials with the lowest objective, ties to the lower trial number"""
    complete = [trial for trial in record["trials"] if trial["state"] == "COMPLETE"]
    return sorted(complete, key=lambda trial: (trial["objective"], trial["number"]))[:k]


# Measurement (a): range-finding edge check and tree cap


def position_in_range(value, definition: dict) -> float:
    """Relative position 0..1 of a value within the (log-)range of a numeric parameter definition"""
    low, high = float(definition["low"]), float(definition["high"])
    if definition.get("log"):
        low, high, value = math.log(low), math.log(high), math.log(float(value))
    return (float(value) - low) / (high - low)


def _vote(flags: list, minimum_share: float = MAJORITY_SHARE) -> bool:
    return bool(flags) and sum(flags) > minimum_share * len(flags)


def parameter_edge_rows(record: dict, space: "tuning.SearchSpace", best_k: int, edge_share: float,
                        categorical_levels: dict) -> list[dict]:
    """Per hyperparameter of one range-finding record: where the best k trials sit in the (log-)range, the share in
    the outer `edge_share` on either side and the majority vote. A categorical parameter (the window included, its
    levels in `categorical_levels`) is an edge hit if a majority of the best k sits on the first level or on the
    last level of its list (rule `categorical_edge`)."""
    best = best_trials(record, best_k)
    rows = []
    definitions = {**space.parameters, **{name: dict(type="categorical", choices=list(levels))
                                          for name, levels in categorical_levels.items()}}
    for name, definition in definitions.items():
        base = dict(community_id=record["community_id"], target=record["target"], arm=record["arm"], parameter=name,
                    n_best=len(best), scale=("categorical" if definition["type"] == "categorical" else
                                             "log" if definition.get("log") else "linear"))
        if definition["type"] == "categorical":
            levels = [trial["params"][name] for trial in best if name in trial["params"]]
            first, last = definition["choices"][0], definition["choices"][-1]
            low_flags = [level == first for level in levels]
            high_flags = [level == last for level in levels]
            hit_low, hit_high = _vote(low_flags), _vote(high_flags)
            rows.append(dict(base, low_bound=first, high_bound=last, values=json.dumps(levels), positions="[]",
                             share_low=_share(low_flags), share_high=_share(high_flags),
                             edge_hit=("low" if hit_low else "high" if hit_high else None)))
            continue
        usable = [trial for trial in best
                  if not (definition["type"] == "float_or_zero" and trial["params"].get(f"{name}__is_zero"))]
        values = [trial["params"][name] for trial in usable]
        positions = [position_in_range(value, definition) for value in values]
        low_flags = [position <= edge_share for position in positions]
        high_flags = [position >= 1 - edge_share for position in positions]
        hit_low, hit_high = _vote(low_flags), _vote(high_flags)
        rows.append(dict(base, low_bound=definition["low"], high_bound=definition["high"], values=json.dumps(values),
                         positions=json.dumps([round(position, 6) for position in positions]),
                         share_low=_share(low_flags), share_high=_share(high_flags),
                         edge_hit=("low" if hit_low else "high" if hit_high else None),
                         n_zero_level=len(best) - len(usable)))
    return rows


def _share(flags: list) -> float | None:
    return sum(flags) / len(flags) if flags else None


def staged_loss_at_caps(record: dict, stages: tuple) -> dict:
    """Truncation loss per cap in `stages` of one range-finding record: the best staged objective over all complete
    trials and all stages <= cap against the best over every stage, ratio - 1. A complete trial without staged
    objectives makes the record unusable for the rule (there is no value to use in its place), so it raises."""
    best_by_stage = {}
    for trial in record["trials"]:
        if trial["state"] != "COMPLETE":
            continue
        staged = trial["staged_objectives"]
        if not staged:
            raise ValueError(f"{record['study_name']}: complete trial {trial['number']} has no staged_objectives; "
                             "this is not a range-finding record (run_tuning_study.py --range_finding, "
                             "rule key range_finding.tree_fit)")
        for stage in stages:
            value = staged.get(str(stage))
            if value is None:
                raise ValueError(f"{record['study_name']}: trial {trial['number']} lacks the stage {stage}")
            best_by_stage[stage] = min(best_by_stage.get(stage, math.inf), float(value))
    if not best_by_stage:
        raise ValueError(f"{record['study_name']}: no complete trial")
    overall = min(best_by_stage.values())
    losses = {}
    for cap in stages:
        best_up_to_cap = min(value for stage, value in best_by_stage.items() if stage <= cap)
        losses[cap] = best_up_to_cap / overall - 1.0
    return losses


def tree_cap(records: list[dict], stages, threshold: float) -> dict:
    """The smallest stage whose truncation loss is <= `threshold` on every record (every community and target) of
    the arm. The largest stage has loss 0 and always qualifies."""
    stages = tuple(sorted(int(stage) for stage in stages))
    per_unit = {}
    for record in records:
        per_unit[f"community{record['community_id']}_{record['target']}"] = staged_loss_at_caps(record, stages)
    worst = {cap: max(losses[cap] for losses in per_unit.values()) for cap in stages}
    chosen = next(cap for cap in stages if worst[cap] <= threshold)
    return dict(stages=list(stages), threshold=threshold, per_unit_loss=per_unit, worst_loss_per_cap=worst,
                cap=chosen, rule="smallest stage whose truncation loss is <= threshold on every unit")


def arm_edge_summary(rows: list[dict]) -> list[dict]:
    """Across the units of an arm: which side a parameter is hit on, and whether the range is widened (any unit
    hits it: no winner may lie within the outer 10 %)"""
    frame = pd.DataFrame(rows)
    summary = []
    for name, group in frame.groupby("parameter", sort=False):
        low_units = [f"community{r.community_id}_{r.target}" for r in group.itertuples() if r.edge_hit == "low"]
        high_units = [f"community{r.community_id}_{r.target}" for r in group.itertuples() if r.edge_hit == "high"]
        summary.append(dict(parameter=name, n_units=len(group), units_hit_low=low_units, units_hit_high=high_units,
                            widen=("both" if low_units and high_units else "low" if low_units
                                   else "high" if high_units else None)))
    return summary


def range_finding_report(records: list[dict], space: "tuning.SearchSpace", rule: dict, space_sha256_in_records: set,
                         label: str) -> dict:
    """Range-finding read-out of one arm: edge hits per parameter and unit, the tree-count cap, the unit overview and
    the space hashes"""
    settings = rule["range_finding"]
    arm = space.arm
    arm_records = sorted((r for r in records if r["arm"] == arm), key=lambda r: (r["community_id"], r["target"]))
    if not arm_records:
        raise ValueError(f"no range-finding record for arm {arm}")
    sections = {record["config"]["space_section"] for record in arm_records}
    if sections != {"prerun"}:
        raise ValueError(f"{arm}: records were run on space sections {sorted(sections)}, range-finding needs prerun")
    categorical_levels = {}
    if rule.get("training_window_search") and any(tuning.WINDOW_PARAMETER in trial["params"]
                                                  for record in arm_records for trial in record["trials"]):
        categorical_levels[tuning.WINDOW_PARAMETER] = list(tuning.window_search_for(rule, arm).levels)
    rows = []
    for record in arm_records:
        rows.extend(parameter_edge_rows(record, space, int(settings["best_k"]), float(settings["edge_share"]),
                                        categorical_levels))
    cap = None
    if space.tree_param is not None:
        cap = tree_cap(arm_records, settings["tree_stages"], float(settings["tree_loss_threshold"]))
    unit_overview = [dict(community_id=r["community_id"], target=r["target"], replicate=r["replicate"],
                          device=r["device"], model_class=r["model_class"], n_trials_completed=r["n_trials_completed"],
                          n_trials_failed=r["n_trials_failed"], n_search_origins=len(r["search_origins"]),
                          git_commit=r["git_commit"], git_tag=r["git_tag"]) for r in arm_records]
    return dict(
        arm=arm, label=label, space_section="prerun", space_sha256_file=space.space_sha256,
        space_sha256_in_records=sorted(space_sha256_in_records),
        space_file_matches_records=space_sha256_in_records == {space.space_sha256},
        edge_rule=dict(best_k=settings["best_k"], edge_share=settings["edge_share"], vote=settings["edge_vote"],
                       vote_reading="strictly more than half of the best k on one side",
                       categorical=settings["categorical_edge"]),
        units=unit_overview, per_unit_parameters=rows, per_parameter=arm_edge_summary(rows),
        tree_param=space.tree_param, tree_cap=cap)


# Measurement (b): best-so-far configuration per checkpoint scored on the pilot hold-out H


def incumbent_trajectory(record: dict, checkpoints, include_last: bool = True) -> pd.DataFrame:
    """Per checkpoint t the best-so-far trial among the first t budget-counting trials and the default row.

    A trial replaces the incumbent only if its S_p objective is strictly lower, so ties go to the default, then to
    the lowest trial number (as `tuning._winner`). A checkpoint beyond the trials of the record is omitted (it was not
    reached); `is_last` marks the row at the record's last trial."""
    counted = counted_trials(record)
    default_objective = float(record["default_row"]["objective"])
    wanted = [(int(t), False) for t in checkpoints if int(t) <= len(counted)]
    if include_last and counted:
        wanted.append((len(counted), True))
    rows = []
    for t, is_last in wanted:
        incumbent = None
        for trial in counted[:t]:
            if trial["state"] != "COMPLETE":
                continue
            reference = default_objective if incumbent is None else incumbent["objective"]
            if trial["objective"] < reference:
                incumbent = trial
        rows.append(dict(
            checkpoint=t, is_last=is_last, source=DEFAULT_CANDIDATE if incumbent is None else "trial",
            trial_number=None if incumbent is None else incumbent["number"],
            objective_sp=default_objective if incumbent is None else incumbent["objective"],
            default_objective_sp=default_objective,
            params=None if incumbent is None else dict(incumbent["params"])))
    return pd.DataFrame(rows, columns=["checkpoint", "is_last", "source", "trial_number", "objective_sp",
                                       "default_objective_sp", "params"])


def candidate_key(source: str, trial_number) -> str:
    """`default` for the default row, else `trial<number>`."""
    return DEFAULT_CANDIDATE if source == DEFAULT_CANDIDATE else f"trial{int(trial_number)}"


def per_origin_objective(predictions: pd.DataFrame) -> pd.Series:
    """The tuner's objective (`tuning.objective_value`) of each origin alone; NaN where an origin failed"""
    return pd.Series({origin: tuning.objective_value(group) for origin, group in predictions.groupby("origin")})


def assert_holdout_clean(holdout_origins, record: dict, split: dict | None, tuning_end_local: str,
                         horizon_hours: int = 72, timezone: str = "Europe/Vienna") -> pd.DatetimeIndex:
    """Refuses an H that overlaps the record's search origins, a check block or gap (when `split` is given), has an
    origin whose horizon reaches past the cut, or an origin at or after 2025-06-03 local; search origins inside H or
    within `horizon_hours` of an H origin (its gap) are refused as well"""
    origins = pd.DatetimeIndex(holdout_origins)
    if origins.tz is None:
        raise HoldoutRefused("hold-out origins must be tz-aware")
    if len(origins) == 0:
        raise HoldoutRefused("the hold-out set is empty")
    searched = pd.DatetimeIndex(pd.to_datetime(record["search_origins"], utc=True))
    overlap = origins.tz_convert("UTC").intersection(searched)
    if len(overlap):
        raise HoldoutRefused(f"{len(overlap)} hold-out origins are search origins of {record['study_name']}, "
                         f"first {overlap[0]}")
    distance = np.abs(searched.values[:, None] - origins.tz_convert("UTC").values[None, :]).min(axis=1)
    inside = np.flatnonzero(distance < np.timedelta64(horizon_hours, "h"))
    if len(inside):
        raise HoldoutRefused(f"search origin {searched[inside[0]]} of {record['study_name']} lies in the hold-out or "
                             f"within {horizon_hours} h of it")
    if split is not None:
        try:
            tuning.check_record_origins(origins, split)
        except ValueError as error:
            raise HoldoutRefused(str(error)) from error
    cut = pd.Timestamp(tuning_end_local)
    cut = cut.tz_localize(timezone) if cut.tzinfo is None else cut.tz_convert(timezone)
    never = pd.Timestamp(PILOT_NEVER_ORIGIN_LOCAL).tz_localize(timezone)
    if (origins + pd.Timedelta(hours=horizon_hours) > cut).any():
        raise HoldoutRefused(f"a hold-out origin has its {horizon_hours} h horizon past the cut {cut}")
    if (origins >= never).any() or (origins >= cut).any():
        raise HoldoutRefused(f"a hold-out origin lies at or after {PILOT_NEVER_ORIGIN_LOCAL}")
    return origins


def score_on_holdout(record: dict, incumbents: pd.DataFrame, evaluate, holdout_origins, *, split=None,
                     tuning_end_local: str | None = None, horizon_hours: int = 72):
    """Scores every distinct incumbent and the default row on H through `evaluate(candidate)`.

    `candidate` is `dict(source, trial_number, params)`; `evaluate` returns a `tuning.EvalResult` (outside the tests:
    `make_evaluator`, which is `tuning.evaluate_config`). Returns `(scores, per_origin)`: `scores` has one row per
    incumbent row with the H-MAE of the incumbent and of the default row (pooled `objective_value`; NaN when an
    origin failed, with `failed_share` and the device read off the fitted model), `per_origin` the per-origin
    objective of each distinct candidate (columns `default`, `trial<N>`) for the paired bootstrap."""
    cut = tuning_end_local or record["tuning_end"]
    origins = assert_holdout_clean(holdout_origins, record, split, cut, horizon_hours)
    candidates = {DEFAULT_CANDIDATE: dict(source=DEFAULT_CANDIDATE, trial_number=None, params=None)}
    for row in incumbents.itertuples():
        if row.source != DEFAULT_CANDIDATE:
            candidates.setdefault(candidate_key(row.source, row.trial_number),
                                  dict(source=row.source, trial_number=int(row.trial_number), params=row.params))
    measured, per_origin = {}, {}
    for key, candidate in candidates.items():
        result = evaluate(candidate)
        per_origin[key] = per_origin_objective(result.predictions)
        measured[key] = dict(
            h_mae=tuning.objective_value(result.predictions),
            failed_share=result.n_failed / len(origins), device=",".join(result.devices) or "unmeasured",
            model_class=",".join(result.model_classes) or "unmeasured")
    per_origin_frame = pd.DataFrame(per_origin)
    rows = []
    for row in incumbents.itertuples():
        key = candidate_key(row.source, row.trial_number)
        rows.append(dict(
            community_id=record["community_id"], arm=record["arm"], target=record["target"],
            replicate=record["replicate"], checkpoint=row.checkpoint, is_last=row.is_last, source=row.source,
            trial_number=row.trial_number,
            objective_sp=row.objective_sp, default_objective_sp=row.default_objective_sp,
            h_mae=measured[key]["h_mae"], default_h_mae=measured[DEFAULT_CANDIDATE]["h_mae"],
            n_h_origins=len(origins), failed_share=measured[key]["failed_share"],
            default_failed_share=measured[DEFAULT_CANDIDATE]["failed_share"], device=measured[key]["device"],
            model_class=measured[key]["model_class"], candidate=key))
    return pd.DataFrame(rows), per_origin_frame


def trial_context(record: dict, candidate: dict, space: "tuning.SearchSpace", base_config: dict, context,
                  spec: dict):
    """The context a trial of the record was fitted in, rebuilt the way `tuning._run_trials` builds it"""
    if candidate["source"] == DEFAULT_CANDIDATE:
        return context
    raw = dict(candidate["params"])
    window = raw.pop(tuning.WINDOW_PARAMETER, None)
    fitted = {**space.fixed, **tuning.resolve_parameters(space, raw)}
    resolved = dict(x_features=list(record["fixed_features"]), model_params=fitted)
    base = context if window is None else tuning.context_for_window(context, window, spec)
    return tuning.context_for_config(base, apply_tuned_parameters(base_config, resolved), spec)


def make_evaluator(record: dict, space: "tuning.SearchSpace", base_config: dict, context, spec: dict, cache,
                   holdout_origins, stop_event=None):
    """`evaluate(candidate)` for `score_on_holdout`: `tuning.evaluate_config` on H through the origin cache"""
    def evaluate(candidate: dict):
        candidate_context = trial_context(record, candidate, space, base_config, context, spec)
        key = tuning.cache_params_key(candidate_context)
        try:
            return tuning.evaluate_config(candidate_context, holdout_origins, cache, key, stop_event)
        finally:
            cache.release(key)
    return evaluate


def pilot_holdout_origins(context, rule: dict) -> tuple[pd.DatetimeIndex, dict]:
    """H of a community (admitted origins of the rule's hold-out blocks) and the check/gap split it lies outside"""
    selected = rule["check_blocks"]["selected_b"]
    split = validation_origin_split(context.origins[0], rule["tuning_end_local"], blocks_for_b(rule, selected),
                                    rule["horizon_hours"], rule["timezone"])
    pilot = pilot_holdout_split(split["search"], rule["pilot"]["holdout_blocks"], rule["tuning_end_local"],
                                rule["horizon_hours"], rule["timezone"])
    return tuning.admitted_origins(context, pilot["holdout"]), split


def block_ids(origins: pd.DatetimeIndex, block_days: int, timezone: str = "Europe/Vienna") -> np.ndarray:
    """Blocks of up to `block_days` consecutive daily origins; a gap of more than one day starts a new block"""
    days = np.array([pd.Timestamp(origin).tz_convert(timezone).date().toordinal() for origin in origins])
    ids, current, length = [], 0, 0
    for position, day in enumerate(days):
        if position and (day - days[position - 1] != 1 or length >= block_days):
            current += 1
            length = 0
        ids.append(current)
        length += 1
    return np.array(ids)


def _aligned(errors_a: pd.Series, errors_b: pd.Series) -> tuple[pd.Series, pd.Series]:
    joint = pd.concat([errors_a, errors_b], axis=1, keys=["a", "b"]).dropna().sort_index()
    return joint["a"], joint["b"]


def paired_block_bootstrap_se(errors_a: pd.Series, errors_b: pd.Series, block_days: int, n_boot: int, seed: int
                              ) -> float:
    """SE of the paired relative difference mean(a)/mean(b) - 1 on the same origins: blocks of consecutive origins
    (`block_days`, at least one week by the rule) are resampled jointly for both series. Origins where either series
    is NaN (a failed origin) leave both."""
    a, b = _aligned(errors_a, errors_b)
    if len(a) < 2:
        raise ValueError("fewer than two common origins")
    ids = block_ids(a.index, block_days)
    n_blocks = ids.max() + 1
    sums_a = np.bincount(ids, weights=a.to_numpy(float))
    sums_b = np.bincount(ids, weights=b.to_numpy(float))
    draws = np.random.default_rng(seed).integers(0, n_blocks, size=(n_boot, n_blocks))
    statistic = sums_a[draws].sum(axis=1) / sums_b[draws].sum(axis=1) - 1.0
    return float(np.std(statistic, ddof=1))


def relative_overtuning(curve: pd.DataFrame) -> pd.Series:
    """Relative overtuning per checkpoint of one curve (Schneider, Bischl and Feurer 2025, "Overtuning in
    Hyperparameter Optimization", AutoML Conference, arXiv:2506.19540, Def. 3.1 Eq. 4, Def. 3.2 Eq. 8; test = H):
    ot_t = H-MAE(incumbent_t) - min over incumbents up to t of H-MAE; relative = ot_t / (H-MAE(default) - that min).
    0 when the incumbent is the default or the denominator is <= 0; NaN where the incumbent's H-MAE is NaN. The
    column `worse_than_default` of `overtuning_table` shows the cases the denominator rule hides. `curve` has the
    columns checkpoint, source, h_mae, default_h_mae, one row per checkpoint."""
    curve = curve.sort_values("checkpoint")
    running_minimum = curve["h_mae"].cummin(skipna=True)
    result = []
    for (_, row), minimum in zip(curve.iterrows(), running_minimum):
        denominator = row["default_h_mae"] - minimum
        if row["source"] == DEFAULT_CANDIDATE or (pd.notna(denominator) and denominator <= 0):
            result.append(0.0)
        elif pd.isna(row["h_mae"]) or pd.isna(denominator):
            result.append(float("nan"))
        else:
            result.append((row["h_mae"] - minimum) / denominator)
    return pd.Series(result, index=curve.index, name="relative_overtuning")


def overtuning_table(scores: pd.DataFrame) -> pd.DataFrame:
    """`scores` of every record with `relative_overtuning` and `worse_than_default` (incumbent H-MAE above the
    default's H-MAE), computed per record on its rows (the `is_last` row is a curve point as well)"""
    parts = []
    for _, group in scores.groupby(["community_id", "arm", "target", "replicate"], sort=False):
        ordered = group.sort_values(["checkpoint", "is_last"])
        ordered = ordered.assign(relative_overtuning=relative_overtuning(ordered).to_numpy(),
                                 worse_than_default=(ordered["h_mae"] > ordered["default_h_mae"]).to_numpy())
        parts.append(ordered)
    return pd.concat(parts, ignore_index=True)


def checkpoint_spread(table: pd.DataFrame) -> pd.DataFrame:
    """Spread of the H-MAE (and relative overtuning) of the incumbent over the TPE replicates, per community, arm,
    target and checkpoint (rows that are not the record's last)"""
    body = table[~table["is_last"]]
    spread = body.groupby(["community_id", "arm", "target", "checkpoint"]).agg(
        n_replicates=("replicate", "nunique"), h_mae_mean=("h_mae", "mean"), h_mae_sd=("h_mae", "std"),
        h_mae_min=("h_mae", "min"), h_mae_max=("h_mae", "max"), default_h_mae=("default_h_mae", "mean"),
        objective_sp_mean=("objective_sp", "mean"), relative_overtuning_mean=("relative_overtuning", "mean"),
        failed_share_max=("failed_share", "max")).reset_index()
    spread["h_mae_range_rel"] = (spread["h_mae_max"] - spread["h_mae_min"]) / spread["h_mae_mean"]
    return spread


def selection_spread(table: pd.DataFrame) -> pd.DataFrame:
    """Spread of the H-MAE of the final incumbent (the `is_last` row) over the TPE replicates"""
    final = table[table["is_last"]]
    spread = final.groupby(["community_id", "arm", "target"]).agg(
        n_replicates=("replicate", "nunique"), h_mae_mean=("h_mae", "mean"), h_mae_sd=("h_mae", "std"),
        h_mae_min=("h_mae", "min"), h_mae_max=("h_mae", "max"), default_h_mae=("default_h_mae", "mean"),
        n_default_final=("source", lambda sources: int((sources == DEFAULT_CANDIDATE).sum()))).reset_index()
    spread["h_mae_range_rel"] = (spread["h_mae_max"] - spread["h_mae_min"]) / spread["h_mae_mean"]
    return spread


# Budget rule T


def budget_steps(errors: dict, checkpoints, block_days: int, n_boot: int, seed: int, min_replicates: int
                 ) -> pd.DataFrame:
    """Per (community, arm, target) and consecutive checkpoint pair (t, t'): the seed-mean per-origin error of the
    incumbent at t and at t' (mean of the per-origin errors over the TPE replicates, then the SE), the relative
    improvement (m_t - m_t') / m_t and the paired SE of that difference on the same H origins.

    `errors` maps (community_id, arm, target, replicate, checkpoint) -> per-origin error Series of the incumbent. A unit
    with fewer than `min_replicates` replicates at both checkpoints of a pair gives no row for it; the pair is listed
    in `result.attrs["skipped_pairs"]`. `checkpoints` is one list or a dict arm -> list (arms hold different numbers
    of trials, see `arm_checkpoints`)."""
    units = sorted({key[:3] for key in errors})
    rows, skipped_pairs = [], []
    for unit in units:
        unit_checkpoints = checkpoints[unit[1]] if isinstance(checkpoints, dict) else checkpoints
        unit_checkpoints = [int(t) for t in unit_checkpoints]
        for earlier, later in zip(unit_checkpoints[:-1], unit_checkpoints[1:]):
            replicates = sorted({key[3] for key in errors if key[:3] == unit and key[4] == earlier} &
                                {key[3] for key in errors if key[:3] == unit and key[4] == later})
            if len(replicates) < min_replicates:
                skipped_pairs.append(dict(community_id=unit[0], arm=unit[1], target=unit[2], checkpoint_from=earlier,
                                          checkpoint_to=later, n_replicates=len(replicates)))
                continue
            frame_from = pd.concat([errors[(*unit, r, earlier)] for r in replicates], axis=1, keys=replicates)
            frame_to = pd.concat([errors[(*unit, r, later)] for r in replicates], axis=1, keys=replicates)
            joint = pd.concat([frame_from, frame_to], axis=1, keys=["from", "to"]).dropna()
            mean_from, mean_to = joint["from"].mean(axis=1), joint["to"].mean(axis=1)
            improvement = 1.0 - mean_to.mean() / mean_from.mean()
            se = paired_block_bootstrap_se(mean_to, mean_from, block_days, n_boot, seed)
            rows.append(dict(community_id=unit[0], arm=unit[1], target=unit[2], checkpoint_from=earlier,
                             checkpoint_to=later, n_replicates=len(replicates), n_origins=len(joint),
                             mean_error_from=mean_from.mean(), mean_error_to=mean_to.mean(),
                             improvement_rel=improvement, paired_se=se, improves_by_more_than_se=improvement > se))
    steps = pd.DataFrame(rows)
    steps.attrs["skipped_pairs"] = skipped_pairs
    return steps


def arm_checkpoints(records: list[dict], checkpoints) -> dict:
    """Per arm the checkpoints that every record of the arm reaches (`counted_trials`); an arm piloted with fewer
    trials than the rule's last checkpoint is never read at, or capped at, a checkpoint nobody observed"""
    reached = {}
    for record in records:
        reached[record["arm"]] = min(reached.get(record["arm"], math.inf), len(counted_trials(record)))
    return {arm: [int(t) for t in checkpoints if int(t) <= number] for arm, number in reached.items()}


def fixed_budget(steps: pd.DataFrame, checkpoints) -> dict:
    """Budget rule. Per unit (community, target) of an arm: T_c = the smallest checkpoint t whose step to
    the next checkpoint does not improve the seed-mean held-out MAE by more than the paired SE (a one-sided check:
    a worsening also stops). If no step qualifies, T_c is the last checkpoint (the cap) and the unit is
    `not_converged`. Arm: T = max over its units (`t_aggregation: max_over_community_target`), `not_converged` if any
    unit is.

    The first-stop reading above is the rule for every arm.
    `T_all_later` (smallest checkpoint after which no later step improves by more than the SE) is descriptive: it is
    reported beside and decides nothing.

    `checkpoints` is one list or a dict arm -> list; the last one is the cap. A T that is the cap because the curve
    never stopped (`not_converged`) and a `T_all_later` that hit it are censored: the labels read ">= <cap>", with
    `censored` / `T_all_later_censored` as booleans, never a checkpoint that was not observed."""
    result = {}
    for arm, arm_steps in steps.groupby("arm"):
        arm_points = [int(t) for t in (checkpoints[arm] if isinstance(checkpoints, dict) else checkpoints)]
        units = {}
        for (community_id, target), unit_steps in arm_steps.groupby(["community_id", "target"]):
            ordered = unit_steps.sort_values("checkpoint_from")
            stop = ordered[~ordered["improves_by_more_than_se"]]
            all_later = [int(row.checkpoint_from) for row in ordered.itertuples()
                         if not ordered[ordered["checkpoint_from"] >= row.checkpoint_from][
                             "improves_by_more_than_se"].any()]
            units[f"community{community_id}_{target}"] = dict(
                T=int(stop["checkpoint_from"].iloc[0]) if len(stop) else arm_points[-1],
                not_converged=bool(not len(stop)), censored=bool(not len(stop)),
                T_label=f"{int(stop['checkpoint_from'].iloc[0])}" if len(stop) else f">= {arm_points[-1]}",
                T_all_later=all_later[0] if all_later else arm_points[-1], T_all_later_censored=not all_later,
                T_all_later_label=f"{all_later[0]}" if all_later else f">= {arm_points[-1]}",
                steps=[dict(checkpoint_from=int(r.checkpoint_from), checkpoint_to=int(r.checkpoint_to),
                            improvement_rel=float(r.improvement_rel), paired_se=float(r.paired_se))
                       for r in ordered.itertuples()],
                all_steps_present=len(ordered) == len(arm_points) - 1)
        arm_censored = any(unit["censored"] for unit in units.values())
        arm_T = max(unit["T"] for unit in units.values())
        result[arm] = dict(T=arm_T, T_label=f">= {arm_T}" if arm_censored else str(arm_T), censored=arm_censored,
                           not_converged=any(unit["not_converged"] for unit in units.values()), units=units,
                           checkpoints=arm_points, complete=True,
                           rule=f"T_c = smallest checkpoint whose step to the next improves the seed-mean H-MAE by "
                                f"no more than the paired SE; T = max over units; last checkpoint "
                                f"{arm_points[-1]} = cap")
    return result


def missing_units(budget: dict, expected: list, with_records: set) -> list[dict]:
    """Units `(community_id, target, arm)` of `expected` that are absent from the budget or hold not every checkpoint
    step"""
    missing = []
    for community_id, target, arm in expected:
        unit = budget.get(arm, {}).get("units", {}).get(f"community{community_id}_{target}")
        if unit is not None and unit["all_steps_present"]:
            continue
        reason = ("no study record" if (community_id, target, arm) not in with_records else
                  "fewer than the required replicates at every checkpoint pair" if unit is None else
                  "fewer than the required replicates at some checkpoint pair")
        missing.append(dict(arm=arm, community_id=community_id, target=target, variant="spread", reason=reason))
    return missing


def mark_incomplete(budget: dict, skipped_units: list[dict]) -> None:
    """An arm with any skipped unit keeps its T but is `complete: false`"""
    for arm, entry in budget.items():
        entry["complete"] = not any(unit["arm"] == arm for unit in skipped_units)


# Measurement (c): thinning comparison


def error_autocorrelation(errors: pd.Series, max_lag: int = 7, timezone: str = "Europe/Vienna") -> dict:
    """Lag 1..max_lag autocorrelation of daily per-origin errors on H; only pairs of origins exactly `lag` days
    apart count (the gap between hold-out blocks makes no pair)"""
    series = errors.dropna()
    series.index = [pd.Timestamp(origin).tz_convert(timezone).normalize().tz_localize(None) for origin in series.index]
    full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))
    centred = full - series.mean()
    variance = float((centred.dropna() ** 2).mean())
    result = {}
    for lag in range(1, max_lag + 1):
        products = (centred * centred.shift(-lag)).dropna()
        result[lag] = float(products.mean() / variance) if len(products) and variance > 0 else float("nan")
    return result


def _paired_ratio_bootstrap(baseline: pd.Series, spreads: list, block_days: int, n_boot: int, rng):
    """Per spread series the point ratio mean(spread)/mean(baseline) - 1 and its block-bootstrap draws; the blocks
    are resampled jointly (one draw for all series), origins any series lacks leave all of them"""
    joint = pd.concat([baseline, *spreads], axis=1).dropna().sort_index()
    ids = block_ids(joint.index, block_days)
    n_blocks = ids.max() + 1
    sums = np.stack([np.bincount(ids, weights=joint.iloc[:, c].to_numpy(float)) for c in range(joint.shape[1])])
    resample = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    points = [joint.iloc[:, c].mean() / joint.iloc[:, 0].mean() - 1.0 for c in range(1, joint.shape[1])]
    draws = [sums[c][resample].sum(axis=1) / sums[0][resample].sum(axis=1) - 1.0 for c in range(1, joint.shape[1])]
    return points, draws


def _summarise_pairs(points: list, draws: list) -> tuple:
    boot = np.mean(np.stack(draws, axis=1), axis=1)
    return len(points), float(np.mean(points)), float(np.std(boot, ddof=1)), float(np.quantile(boot, 0.975))


def thinning_comparison(errors: dict, margin: float, max_paired_se: float, block_days: int, n_boot: int, seed: int,
                        spread_variant: str = "spread", all_variant: str = "all") -> pd.DataFrame:
    """(c): the winner of the thinned search ('spread') against the winner on all of S_p ('all'), both scored on H.

    `errors` maps (community_id, arm, target, variant, replicate) -> per-origin H error Series of the study's final
    incumbent. Decision: per (arm, target) the paired ratio mean(spread)/mean(all) - 1 on
    REPLICATE 1 of the spread variant against replicate 1 of all, per community, averaged over communities; blocks
    are resampled jointly per community. Reported: the average, its bootstrap SE, the one-sided upper 97.5 % bound
    (97.5th percentile of the bootstrap average). Decision `thinned` iff upper bound < margin and SE <= max_paired_se,
    else `all_origins`. The same statistics over all spread replicates (1-3) against
    replicate 1 of all stand beside in the `*_reps_1_3` columns and decide nothing. A community without replicate 1 of
    either variant is counted in `n_units_skipped` and listed with its reason in `result.attrs["skipped_units"]`;
    other replicates are not used in its place."""
    rows, skipped_units = [], []
    for arm, target in sorted({key[1:3] for key in errors}):
        units = {}
        for community_id in sorted({key[0] for key in errors if key[1:3] == (arm, target)}):
            baseline = errors.get((community_id, arm, target, all_variant, 1))
            spreads = {key[4]: errors[key] for key in sorted(errors) if key[:4] == (community_id, arm, target, spread_variant)}
            missing = [name for name, found in ((f"{all_variant} replicate 1", baseline is not None),
                                                (f"{spread_variant} replicate 1", 1 in spreads)) if not found]
            if missing:
                skipped_units.append(dict(arm=arm, community_id=community_id, target=target, variant=spread_variant,
                                          reason=f"no {' and no '.join(missing)} study"))
                continue
            units[community_id] = (baseline, spreads)
        if not units:
            continue
        decision_rng, side_rng = np.random.default_rng(seed), np.random.default_rng(seed)
        decision, side = ([], []), ([], [])
        for baseline, spreads in units.values():
            for target_lists, rng, chosen in ((decision, decision_rng, [spreads[1]]),
                                              (side, side_rng, list(spreads.values()))):
                points, draws = _paired_ratio_bootstrap(baseline, chosen, block_days, n_boot, rng)
                target_lists[0].extend(points)
                target_lists[1].extend(draws)
        n_pairs, ratio, se, upper = _summarise_pairs(*decision)
        side_pairs, side_ratio, side_se, side_upper = _summarise_pairs(*side)
        informative = se <= max_paired_se
        rows.append(dict(arm=arm, target=target, n_units=len(units), n_pairs=n_pairs,
                         n_units_skipped=sum(1 for item in skipped_units if (item["arm"], item["target"]) ==
                                             (arm, target)),
                         mean_paired_ratio_minus_1=ratio, paired_se=se, upper_975=upper,
                         margin=margin, max_paired_se=max_paired_se, informative=informative,
                         decision="thinned" if (informative and upper < margin) else "all_origins",
                         replicates_decision=f"{spread_variant} r1 vs {all_variant} r1",
                         replicates_reps_1_3=f"{spread_variant} r1-r3 vs {all_variant} r1, no decision",
                         n_pairs_reps_1_3=side_pairs, mean_paired_ratio_minus_1_reps_1_3=side_ratio,
                         paired_se_reps_1_3=side_se, upper_975_reps_1_3=side_upper))
    result = pd.DataFrame(rows)
    result.attrs["skipped_units"] = skipped_units
    return result


def check_variant_origins(all_records: list[dict], variant_records: list[dict], variant: str) -> list[dict]:
    """The records carry no origin variant, so it is checked against the all-origins study of the same unit: 'last'
    must be the tail of that study's search origins, 'spread' a subset of them. Returns the mismatches (study,
    variant, reason); a unit without an all-origins study is reported, not passed."""
    pools = {(r["community_id"], r["arm"], r["target"]): pd.DatetimeIndex(pd.to_datetime(r["search_origins"], utc=True))
             for r in all_records}
    problems = []
    for record in variant_records:
        pool = pools.get((record["community_id"], record["arm"], record["target"]))
        origins = pd.DatetimeIndex(pd.to_datetime(record["search_origins"], utc=True))
        if pool is None:
            reason = "no all-origins study for this unit"
        elif variant == "last" and not origins.equals(pool[-len(origins):]):
            reason = "search origins are not the tail of the all-origins study"
        elif variant == "spread" and not origins.isin(pool).all():
            reason = "search origins are not a subset of the all-origins study"
        elif variant not in ("last", "spread"):
            reason = f"no origin check for variant {variant!r}"
        else:
            continue
        problems.append(dict(study=record["study_name"], variant=variant, reason=reason))
    return problems


def thinning_variant_scores(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """(c), every variant: the final incumbent of each study scored on H (rows `is_last` of the scoring tables), one
    row per (community, arm, target, variant, replicate). The decision stays with `thinning_comparison` on 'spread'
    and 'all'; the 'last' variant is reported here and in the autocorrelation, without a decision of its own."""
    columns = ["community_id", "arm", "target", "variant", "replicate", "trial_number", "objective_sp", "h_mae",
               "default_h_mae", "n_h_origins", "failed_share", "device", "model_class", "space_file_matches_record"]
    frame = pd.concat(tables, ignore_index=True)
    final = frame[frame["is_last"].astype(bool)]
    return final[columns].sort_values(["arm", "target", "community_id", "variant", "replicate"]).reset_index(drop=True)
