"""Checks the grid driver runs in code: the common sample, leakage by substitution and seed determinism.

The outage mask itself is applied in `cell_runner` and is not checked here.

The common sample is the one the scoring module applies, not a second implementation, at two levels:
`control` (every origin the control arm covers) and `intersection` (every origin every roster arm covers).
Each normalisation level is reported on its own, so per-meter and raw cells are never pooled.
"""

import logging

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run.cell_runner import (
    PERTURB_HISTORY_NOISE,
    PERTURB_TARGET_NOISE,
    PERTURB_WEATHER_SHUFFLE,
    CellContext,
    build_origin_inputs,
    fit_arm,
    predict_arm,
    run_cell,
)
from rec_forecasting_benchmark.benchmark.scoring.scoring import common_sample, origin_statistics

LOGGER = logging.getLogger("benchmark.run.invariants")

QUADRUPLE = ["community_id", "target", "window", "origin"]
EMPTY_COLUMNS = ["normalisation", "level", "target", "arms", "tiers", "kept_quadruples", "removed_quadruples"]
DEFAULT_NORMALISATION = "raw"


def _quadruples(frame: pd.DataFrame) -> int:
    return 0 if frame.empty else len(frame[QUADRUPLE].drop_duplicates())


def common_sample_report(prediction_frames, control_arm: str, arms: list[str] | None = None,
                         tiers: list[str] | None = None) -> pd.DataFrame:
    """The common sample at the control and intersection levels, per normalisation level; a log table, not a filter.

    A weather free arm runs in the analysis tier only (its forecast-tier cells are aliases), so a family
    is compared over the tiers every one of its arms covers, while the control level uses the
    declared tier list.

    Args:
        prediction_frames: one prediction table or an iterable of them (`persistence.PREDICTION_COLUMNS`).
        control_arm: arm of the `control` level (every origin it covers).
        arms: arms of the `intersection` level; None takes every arm present.
        tiers: declared tiers; None takes every tier present.

    Returns:
        One row per normalisation, level (`control`, `intersection`) and target: `arms`, `tiers`,
        `kept_quadruples` and `removed_quadruples` (distinct (community_id, target, window, origin)).
    """
    frames = [prediction_frames] if isinstance(prediction_frames, pd.DataFrame) else list(prediction_frames)
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=EMPTY_COLUMNS)
    # the scoring keys do not carry the normalisation axis, so each level is pooled on its own
    by_level: dict[str, list[pd.DataFrame]] = {}
    for frame in frames:
        level = str(frame["normalisation"].iloc[0]) if "normalisation" in frame else DEFAULT_NORMALISATION
        by_level.setdefault(level, []).append(frame)

    rows = []
    for level in sorted(by_level):
        subset = origin_statistics(by_level[level])
        if subset.empty:
            continue
        present = sorted(subset.arm.unique())
        if not present:
            continue
        tiers_by_arm = {arm: set(subset[subset.arm == arm].tier.unique()) for arm in present}
        declared = set(tiers) if tiers else set(subset.tier.unique())
        if control_arm in present:
            control_tiers = sorted(tiers_by_arm[control_arm] & declared)
            kept, removed = common_sample(subset, present, "control", control_arm, tiers=control_tiers)
            rows.append(dict(normalisation=level, level="control", target="all", arms=control_arm,
                             tiers=",".join(control_tiers), kept_quadruples=_quadruples(kept),
                             removed_quadruples=removed))
        else:
            LOGGER.warning("control arm '%s' is not among the cells, the control level is not checked", control_arm)
        family = list(arms) if arms else present
        for target in sorted(subset.target.unique()):
            target_stats = subset[subset.target == target]
            family_here = [arm for arm in family if arm in set(target_stats.arm.unique())]
            if len(family_here) < 2:
                continue
            family_tiers = sorted(set.intersection(*[tiers_by_arm[arm] for arm in family_here]) & declared)
            if not family_tiers:
                LOGGER.warning("the arms %s share no tier, the intersection level is not checked", family_here)
                continue
            # common sample: origins every arm of the family produced and none failed at, over their shared tiers
            kept, removed = common_sample(target_stats, family_here, "intersection", control_arm,
                                          tiers=family_tiers)
            rows.append(dict(normalisation=level, level="intersection", target=target,
                             arms=",".join(family_here), tiers=",".join(family_tiers),
                             kept_quadruples=_quadruples(kept), removed_quadruples=removed))
    report = pd.DataFrame(rows)
    if len(report) and report.removed_quadruples.sum():
        LOGGER.warning("common sample removed %d (community, target, window, origin) quadruples over %d levels",
                       int(report.removed_quadruples.sum()), len(report))
    return report


def check_seed_determinism(context: CellContext, max_origins: int = 2) -> dict:
    """Same seed twice must give identical predictions on the first scored origins of the cell"""
    limited = _limit_origins(context, max_origins)
    first = run_cell(limited).predictions
    second = run_cell(limited).predictions
    if first.empty or second.empty:
        return dict(passes=None, max_abs_diff=None, n_rows=0, note="no scored origin among the first ones")
    difference = float(np.nanmax(np.abs(first["prediction"].to_numpy() - second["prediction"].to_numpy())))
    return dict(passes=difference == 0.0, max_abs_diff=difference, n_rows=len(first))


def check_leakage_by_substitution(context: CellContext, origin: pd.Timestamp | None = None) -> dict:
    """Noise in the horizon target must leave the predictions unchanged; shuffled horizon weather
    must change them for a covariate arm; noise in the recent *history* target must change them for
    every arm. The model is fitted once, the training rows are untouched.

    The history probe is the positive control and it is the reason this check means anything. The
    horizon-target probe alone cannot fail: `x_test` is built from the engineered feature columns,
    which never include the raw target, so the horizon target is NaN by construction and the probe
    returns 0.0 for every arm whether or not a leak exists elsewhere. It is kept as a regression
    guard on that construction, not as evidence.

    How the control is applied depends on how the arm reads its history. An arm that declares
    `conditions_on_prediction_history = False` - SARIMAX, because statsmodels' `forecast` conditions
    on the fitted sample and ignores the prediction frame's history - is **refitted** on the
    perturbed window. Re-predicting it would move nothing by construction and would read as a
    leakage failure instead of a property of the arm.
    """
    origin, inputs = _first_scored_origin(context, origin)
    if inputs is None:
        return dict(passes=None, note="no scorable origin")
    model, _ = fit_arm(context, inputs)
    baseline = predict_arm(model, context, inputs)
    results = dict(origin=str(origin), covariates=bool(context.arm_spec.get("covariates", False)),
                   history_probe="repredict")
    for perturbation in (PERTURB_TARGET_NOISE, PERTURB_WEATHER_SHUFFLE, PERTURB_HISTORY_NOISE):
        perturbed, reason = build_origin_inputs(context, origin, perturbation=perturbation,
                                                rng=np.random.default_rng(20260918))
        if reason is not None:
            results[perturbation] = None
            continue
        if perturbation == PERTURB_HISTORY_NOISE and not getattr(
                model, "conditions_on_prediction_history", True):
            perturbed_model, _ = fit_arm(context, perturbed)
            prediction = predict_arm(perturbed_model, context, perturbed)
            results["history_probe"] = "refit"
        else:
            prediction = predict_arm(model, context, perturbed)
        results[perturbation] = float(np.nanmax(np.abs(prediction - baseline)))
    target_unchanged = results.get(PERTURB_TARGET_NOISE) == 0.0
    weather_changes = (results.get(PERTURB_WEATHER_SHUFFLE) or 0.0) > 0.0
    history_changes = (results.get(PERTURB_HISTORY_NOISE) or 0.0) > 0.0
    results["probe_has_power"] = history_changes
    results["passes"] = (target_unchanged and history_changes
                         and (weather_changes or not results["covariates"]))
    return results


def _limit_origins(context: CellContext, max_origins: int) -> CellContext:
    scorable = []
    for origin in context.origins:
        inputs, reason = build_origin_inputs(context, origin)
        if reason is None:
            scorable.append(origin)
        if len(scorable) >= max_origins:
            break
    limited = CellContext(**{**context.__dict__, "origins": pd.DatetimeIndex(scorable)})
    return limited


def _first_scored_origin(context: CellContext, origin: pd.Timestamp | None):
    candidates = [origin] if origin is not None else list(context.origins)
    for candidate in candidates:
        inputs, reason = build_origin_inputs(context, candidate)
        if reason is None:
            return candidate, inputs
    return None, None
