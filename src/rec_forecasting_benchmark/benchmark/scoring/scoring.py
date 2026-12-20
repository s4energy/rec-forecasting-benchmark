"""Scoring of the benchmark prediction tables.

MASE per (community, target, arm, tier, window, normalisation, seed, lead day): the numerator pools
every (origin, hour) error of the lead day, the denominator is one in-sample seasonal-difference
constant per (community, target) over whole Europe/Vienna days. The 72 h and 24-72 h values pool the
sufficient statistics of lead days 1-3 and 2-3 and compute every metric once (`pool_scores`). Across
communities the equal-weight geometric mean.

Pooling happens on sufficient statistics kept per origin, so the common-sample restriction can be
applied to origins before anything is pooled. The (arm, tier) cells a common sample requires are
declared by the caller, never inferred from what happens to lie on disk.
"""

import logging
from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("benchmark.scoring.scoring")

CELL_KEYS = ["community_id", "target", "arm", "tier", "window", "seed"]
HOURS_PER_LEAD_DAY = 24
LEAD_DAYS = (1, 2, 3)
LEVEL_72H = "72h"
LEVEL_24_72H = "24-72h"  # lead days 2-3, i.e. lead hours 24..71
LEVELS = tuple(str(day) for day in LEAD_DAYS) + (LEVEL_72H, LEVEL_24_72H)
LEVEL_MEMBERS = {LEVEL_72H: ("1", "2", "3"), LEVEL_24_72H: ("2", "3")}
HORIZON_HOURS = 72
HOURS_PER_DAY = 24
METRIC_COLUMNS = ["mase", "mae", "rmse", "nrmse", "bias", "r2"]
GENERATION_TARGET = "generation"
DENOMINATOR_LEVEL_FLOOR = 0.02
DENOMINATOR_NONZERO_FLOOR = 0.5
COMMON_SAMPLE_LEVELS = ("control", "intersection")
LOCAL_TIMEZONE = "Europe/Vienna"
NORMALISATION_COLUMN = "normalisation"
RAW_NORMALISATION = "raw"
PER_METER_NORMALISATION = "per_meter"
FAILED_COLUMN = "failed"
FAILED_HOURS_COLUMN = "n_failed_hours"
ALIAS_COLUMN = "aliased"
MAX_FAILED_CELL_SHARE = 0.05


def cell_keys(frame: pd.DataFrame) -> list[str]:
    """`CELL_KEYS`, plus the normalisation level when the grid driver carries one.

    Without this a raw and a per-meter cell of the same arm would be pooled into one MASE.
    """
    keys = CELL_KEYS + ([NORMALISATION_COLUMN] if NORMALISATION_COLUMN in frame.columns else [])
    return keys + ([ALIAS_COLUMN] if ALIAS_COLUMN in frame.columns else [])


def lead_day_from_lead_hour(lead_hour):
    """Lead day 1 is positions 0-23 of the horizon, day 2 24-47, day 3 48-71.

    A position outside 0..71 is a malformed prediction table, not a fourth lead day: it would
    produce a `lead_day` of 4 or 0 that joins no aggregate level and vanishes from the report
    without a warning.
    """
    values = np.asarray(lead_hour)
    if np.any(values < 0) or np.any(values >= HORIZON_HOURS):
        outside = np.unique(values[(values < 0) | (values >= HORIZON_HOURS)])
        raise ValueError(f"lead hours outside the {HORIZON_HOURS} h horizon: {outside[:5].tolist()}")
    return values // HOURS_PER_DAY + 1


def local_window_bounds(start, end, timezone: str = LOCAL_TIMEZONE) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[start, end] read as whole local days, returned as the half-open UTC instant pair"""
    def local_naive(value):
        stamp = pd.Timestamp(value)
        return stamp.tz_convert(timezone).tz_localize(None) if stamp.tzinfo is not None else stamp

    start_local = local_naive(start)
    end_local = local_naive(end)
    end_exclusive_local = (end_local.normalize() + pd.Timedelta(days=1) if end_local == end_local.normalize()
                           else end_local)
    return (start_local.tz_localize(timezone).tz_convert("UTC"),
            end_exclusive_local.tz_localize(timezone).tz_convert("UTC"))


def seasonal_difference_denominator(series: pd.Series, start, end, m: int = 168,
                                    timezone: str = LOCAL_TIMEZONE) -> dict:
    """MASE denominator over [start, end]: the mean absolute seasonal difference at lag `m` (as in the M4
    competition), with the degeneracy-floor verdicts.

    The level floor alone decides `passes_floor`; the non-zero share and
    its check `passes_nonzero_floor` are reported but do not exclude.

    `series` is indexed by UTC hourly time; it is put on a gap-free hourly grid first so the lag is
    a lag in time, not in position. Both ends of the window are inclusive whole `timezone` days, the
    same day boundary the origins and the horizons use, so a DST day contributes its 23 or 25 hours.

    Args:
        series: hourly target values indexed by UTC time.
        start: first local day of the window (inclusive), read in `timezone`.
        end: last local day of the window (inclusive), read in `timezone`.
        m: seasonal lag in hours (168 = one week).

    Returns:
        Dict with `denominator` (in the unit of `series`), `in_sample_mean`, `nonzero_share`, the hour counts
        `n_hours`, `n_differences`, `n_hours_null`, and the verdicts `passes_level_floor`, `passes_nonzero_floor`,
        `passes_floor`.
    """
    start_utc, end_utc = local_window_bounds(start, end, timezone)
    hours = pd.date_range(start_utc, end_utc - pd.Timedelta(hours=1), freq="h")
    values = pd.to_numeric(series, errors="coerce").reindex(hours)
    differences = (values - values.shift(m)).dropna()
    in_sample_mean = float(values.mean()) if values.notna().any() else np.nan
    denominator = float(differences.abs().mean()) if len(differences) else np.nan
    nonzero_share = float((differences != 0).mean()) if len(differences) else np.nan
    passes_level_floor = bool(np.isfinite(denominator) and np.isfinite(in_sample_mean)
                              and denominator >= DENOMINATOR_LEVEL_FLOOR * in_sample_mean and denominator > 0)
    passes_nonzero_floor = bool(np.isfinite(nonzero_share) and nonzero_share >= DENOMINATOR_NONZERO_FLOOR)
    return dict(denominator=denominator, in_sample_mean=in_sample_mean, nonzero_share=nonzero_share,
                n_hours=int(len(hours)), n_differences=int(len(differences)),
                n_hours_null=int(values.isna().sum()),
                passes_level_floor=passes_level_floor, passes_nonzero_floor=passes_nonzero_floor,
                passes_floor=passes_level_floor)


def mase_denominators(series_by_community_target: Mapping[tuple[int, str], pd.Series] | Callable[[int, str], pd.Series],
                      start, end, m: int = 168, keys: list[tuple[int, str]] | None = None,
                      timezone: str = LOCAL_TIMEZONE) -> pd.DataFrame:
    """One row per (community_id, target) with the constant, the in-sample mean and the floor verdicts.

    Args:
        series_by_community_target: a mapping (community_id, target) -> hourly series indexed by UTC time, or a
            callable of (community_id, target) that returns such a series.
        start: first local day of the denominator window (inclusive, Europe/Vienna by default).
        end: last local day of the denominator window (inclusive).
        m: seasonal lag in hours.
        keys: the (community_id, target) pairs to load; required when the source is a callable.

    Returns:
        One row per (community_id, target) with the columns of `seasonal_difference_denominator`.

    Raises:
        ValueError: a callable source without `keys`.
    """
    if callable(series_by_community_target):
        if keys is None:
            raise ValueError("a callable series source needs the (community_id, target) keys to load")
        pairs = [(community_id, target, series_by_community_target(community_id, target))
                 for community_id, target in keys]
    else:
        pairs = [(community_id, target, series)
                 for (community_id, target), series in series_by_community_target.items()]
    rows = [dict(community_id=int(community_id), target=target,
                 **seasonal_difference_denominator(series, start, end, m, timezone))
            for community_id, target, series in pairs]
    frame = pd.DataFrame(rows, columns=["community_id", "target", "denominator", "in_sample_mean", "nonzero_share",
                                        "n_hours", "n_differences", "n_hours_null", "passes_level_floor",
                                        "passes_nonzero_floor", "passes_floor"])
    for _, row in frame[~frame.passes_floor].iterrows():
        LOGGER.warning("community %s %s fails the denominator floor: denominator %.4g, mean %.4g, nonzero share %.3f",
                       row.community_id, row.target, row.denominator, row.in_sample_mean, row.nonzero_share)
    for _, row in frame[frame.passes_floor & ~frame.passes_nonzero_floor].iterrows():
        LOGGER.info("community %s %s passes the level floor but has nonzero share %.3f (reported only)",
                    row.community_id, row.target, row.nonzero_share)
    return frame


def prepare_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Null truth dropped, generation predictions clipped at 0, lead day attached.

    A null *prediction* is a fit failure, not a shorter sample: it
    would leave that arm scored on fewer hours than every other arm at the same origin, which the
    origin-level common sample cannot see. Such hours are only accepted in a cell the grid driver
    flagged `failed`; anywhere else they raise. Flagged rows are kept, not dropped, because
    only a visible failure can be removed from every other arm of the contrast as well (`origin_statistics`).

    Raises:
        ValueError: a null prediction on a non-null truth hour in a row not flagged `failed`, or a lead hour
            outside 0..71.
    """
    frame = predictions.loc[predictions.truth.notna()].copy()
    missing_prediction = frame.prediction.isna()
    if missing_prediction.any():
        if FAILED_COLUMN in frame.columns:
            flagged = frame[FAILED_COLUMN].fillna(False).astype(bool)
        else:
            flagged = pd.Series(False, index=frame.index)
        unflagged = missing_prediction & ~flagged
        if unflagged.any():
            cells = frame.loc[unflagged, [key for key in CELL_KEYS if key in frame.columns]].drop_duplicates()
            raise ValueError(f"{int(unflagged.sum())} null predictions on non-null truth hours in cells that "
                             f"carry no `{FAILED_COLUMN}` flag; "
                             f"cells: {cells.to_dict('records')}")
        LOGGER.warning("%d null-prediction hours of %d cells flagged `%s`; their origins leave every contrast",
                       int(missing_prediction.sum()),
                       len(frame.loc[missing_prediction, [key for key in CELL_KEYS if key in frame.columns]]
                           .drop_duplicates()), FAILED_COLUMN)
    frame = frame.copy()
    is_generation = frame.target == GENERATION_TARGET
    frame.loc[is_generation, "prediction"] = frame.loc[is_generation, "prediction"].clip(lower=0.0)
    frame["lead_day"] = lead_day_from_lead_hour(frame.lead_hour)
    return frame


def origin_statistics(prediction_frames) -> pd.DataFrame:
    """Sufficient statistics per (cell, origin, lead day): everything the pooled metrics are built from.

    `n_failed_hours` counts the hours a cell flagged `failed`. Such an origin is not pooled for that
    cell (`pool_scores`) nor, through `common_sample`, for any other cell of the contrast: a failed
    origin has no prediction, and an arm must not be compared on origins its neighbours were not.

    Args:
        prediction_frames: one prediction table or a list of them (columns of `persistence.PREDICTION_COLUMNS`;
            `origin` and `time` in UTC, `lead_hour` 0..71).

    Returns:
        One row per (cell keys, origin, lead_day) with `n_hours`, `sum_abs_error`, `sum_squared_error`,
        `sum_error`, `sum_truth`, `sum_squared_truth` and `n_failed_hours`.
    """
    frames = [prediction_frames] if isinstance(prediction_frames, pd.DataFrame) else list(prediction_frames)
    if not frames:
        return pd.DataFrame(columns=CELL_KEYS + ["origin", "lead_day", FAILED_HOURS_COLUMN])
    frame = prepare_predictions(pd.concat(frames, ignore_index=True))
    keys = cell_keys(frame) + ["origin", "lead_day"]
    error = frame.prediction - frame.truth
    unflagged_rows = (int(frame[FAILED_COLUMN].isna().sum()) if FAILED_COLUMN in frame.columns
                      else len(frame))
    if unflagged_rows:
        LOGGER.warning("%d of %d rows carry no `%s` flag and are scored as healthy; a substitute value "
                       "in them would count as the arm's forecast", unflagged_rows, len(frame), FAILED_COLUMN)
    failed = (frame[FAILED_COLUMN].fillna(False).astype(bool) if FAILED_COLUMN in frame.columns
              else pd.Series(False, index=frame.index))
    frame = frame.assign(abs_error=error.abs(), squared_error=error ** 2, error=error,
                         squared_truth=frame.truth ** 2, failed_hour=failed.astype(int))
    statistics = frame.groupby(keys, observed=True, sort=True).agg(
        n_hours=("error", "count"), sum_abs_error=("abs_error", "sum"), sum_squared_error=("squared_error", "sum"),
        sum_error=("error", "sum"), sum_truth=("truth", "sum"), sum_squared_truth=("squared_truth", "sum"),
        n_failed_hours=("failed_hour", "sum"),
    ).reset_index()
    return statistics


def failed_sample_keys(origin_stats: pd.DataFrame, sample_keys: list[str]) -> pd.DataFrame:
    """The sample keys at which any cell of `origin_stats` failed"""
    if FAILED_HOURS_COLUMN not in origin_stats.columns:
        return origin_stats[sample_keys].iloc[0:0]
    return origin_stats.loc[origin_stats[FAILED_HOURS_COLUMN] > 0, sample_keys].drop_duplicates()


def without_keys(frame: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """Rows of `frame` whose values in the columns of `keys` match no row of `keys`"""
    if keys.empty:
        return frame
    marked = frame.merge(keys.assign(_drop=True), on=list(keys.columns), how="left")
    return marked[marked["_drop"].isna()].drop(columns="_drop")


def assert_equal_origins_across_seeds(origin_stats: pd.DataFrame) -> None:
    """Every seed of a cell must be scored on the same origins, else the per-seed MASEs
    are averaged over different samples."""
    if origin_stats.empty or "seed" not in origin_stats.columns:
        return
    keys = [key for key in cell_keys(origin_stats) if key != "seed"]
    per_seed = (origin_stats[keys + ["seed", "origin"]].drop_duplicates()
                .groupby(keys + ["seed"], observed=True).origin.apply(frozenset).rename("origins").reset_index())
    offenders = [tuple(key) for key, group in per_seed.groupby(keys, observed=True)
                 if group.origins.nunique() > 1]
    if offenders:
        raise ValueError(f"the seeds of these cells cover different origins, so their per-seed MASEs are "
                         f"not comparable: {offenders}")


def common_sample(origin_stats: pd.DataFrame, arms: list[str], level: str, control_arm: str = "xgboost",
                  tiers: list[str] | None = None, check_seeds: bool = True,
                  excluded_arms: Mapping[str, list[str]] | None = None,
                  report: dict | None = None) -> tuple[pd.DataFrame, int]:
    """Common sample: keep the (community_id, target, window[, normalisation], origin) keys all declared cells cover.

    `control`: every origin where the control arm exists in every declared tier.
    `intersection`: every origin where every arm of `arms` exists in every declared tier.
    `tiers` is the declared tier list; inferring it from the tables lets a single stray cell of a
    tier an arm does not really run decide the whole sample, so it is only a fallback.

    An origin that failed in a considered cell of a declared tier leaves the sample for every arm.
    Failures of an arm listed in `excluded_arms[target]` (the arms the 5 % rule already removes
    from that target's family) do not count: one arm that fails everywhere would otherwise empty
    the sample of all the others. Such an arm's own failed origins are still never pooled.
    `report`, when given, receives the uncovered and failed removal counts.

    Args:
        origin_stats: output of `origin_statistics`, one row per (cell, origin, lead day).
        arms: the arms whose cells are compared.
        level: `control` or `intersection` (above).
        control_arm: the arm the `control` level requires.
        tiers: the declared weather tiers; None falls back to the tiers present in `origin_stats`.
        check_seeds: run `assert_equal_origins_across_seeds` first.
        excluded_arms: per target, arms whose failures do not remove origins from the sample.
        report: dict updated in place with `uncovered_keys` and `failed_keys`.

    Returns:
        The rows of `origin_stats` (restricted to `arms` and the control arm) on the kept keys, and the number of
        dropped keys.

    Raises:
        ValueError: an unknown `level`, or a required (arm, tier) cell absent from `origin_stats`.
    """
    if level not in COMMON_SAMPLE_LEVELS:
        raise ValueError(f"level must be one of {COMMON_SAMPLE_LEVELS}, got {level!r}")
    required_arms = [control_arm] if level == "control" else list(arms)
    if tiers is None:
        tiers = sorted(origin_stats.tier.unique().tolist())
        LOGGER.warning("no tiers declared for the %s common sample; falling back to the tiers on disk %s",
                       level, tiers)
    tiers = list(tiers)
    frame = origin_stats[origin_stats.arm.isin(set(arms) | set(required_arms))]
    if check_seeds:
        assert_equal_origins_across_seeds(frame)
    required_pairs = [(arm, tier) for arm in required_arms for tier in tiers]
    present = set(map(tuple, frame[["arm", "tier"]].drop_duplicates().to_numpy().tolist()))
    absent = [pair for pair in required_pairs if pair not in present]
    if absent:
        raise ValueError(f"the {level} common sample requires cells that are absent from the prediction "
                         f"tables: {absent}")
    sample_keys = ["community_id", "target", "window", "origin"]
    if NORMALISATION_COLUMN in frame.columns:
        sample_keys.insert(3, NORMALISATION_COLUMN)
    required = frame[frame.arm.isin(required_arms) & frame.tier.isin(tiers)]
    coverage = (required[sample_keys + ["arm", "tier"]].drop_duplicates()
                .groupby(sample_keys, observed=True).size().rename("n_covered").reset_index())
    # intersection: a key stays only if every required (arm, tier) pair produced it
    complete = coverage[coverage.n_covered == len(required_pairs)][sample_keys]
    # an origin that failed in a considered cell leaves the sample for all of them, also at the
    # control level, where coverage alone only asks for the control arm
    counting = frame[frame.tier.isin(tiers)]
    for target, arms_out in (excluded_arms or {}).items():
        counting = counting[~((counting.target == target) & counting.arm.isin(list(arms_out)))]
    failed_keys = failed_sample_keys(counting, sample_keys)
    covered = len(complete)
    complete = without_keys(complete, failed_keys)
    all_keys = frame[sample_keys].drop_duplicates()
    removed = len(all_keys) - len(complete)
    kept = frame.merge(complete, on=sample_keys, how="inner")
    LOGGER.info("common sample %s over %s x %s: %d of %d %s keys kept, %d removed (%d uncovered, %d failed)",
                level, required_arms, tiers, len(complete), len(all_keys), tuple(sample_keys), removed,
                len(all_keys) - covered, covered - len(complete))
    if report is not None:
        report.update(uncovered_keys=len(all_keys) - covered, failed_keys=covered - len(complete))
    return kept.reset_index(drop=True), removed


def common_sample_across_levels(origin_stats: pd.DataFrame, level_column: str, levels,
                                keys=("community_id", "target", "origin")) -> tuple[pd.DataFrame, int]:
    """Keep the `keys` tuples covered by every level of `level_column` and failed at none, so a contrast
    between those levels is read on one common sample."""
    keys = list(keys)
    levels = list(levels)
    frame = origin_stats[origin_stats[level_column].isin(levels)]
    coverage = (frame[keys + [level_column]].drop_duplicates()
                .groupby(keys, observed=True).size().rename("n_levels").reset_index())
    complete = without_keys(coverage[coverage.n_levels == len(levels)][keys], failed_sample_keys(frame, keys))
    all_keys = frame[keys].drop_duplicates()
    removed = len(all_keys) - len(complete)
    kept = frame.merge(complete, on=keys, how="inner")
    LOGGER.info("common sample over %s %s: %d of %d keys kept, %d removed",
                level_column, levels, len(complete), len(all_keys), removed)
    return kept.reset_index(drop=True), removed


def pool_scores(origin_stats: pd.DataFrame, denominators: pd.DataFrame) -> pd.DataFrame:
    """Lead-day metrics pooled over all (origin, hour) pairs; the 72 h and 24-72 h levels pool the sufficient
    statistics of their lead days.

    Args:
        origin_stats: output of `origin_statistics` (usually after `common_sample`).
        denominators: output of `mase_denominators`; needs `community_id`, `target`, `denominator`,
            `in_sample_mean`.

    Returns:
        One row per (cell, level) with `lead_day` in `1`, `2`, `3`, `72h`, `24-72h`, the columns of `METRIC_COLUMNS`,
        `n_hours` and `n_origins`.

    Raises:
        ValueError: a (community_id, target) without a denominator.
    """
    keys = cell_keys(origin_stats)
    if FAILED_HOURS_COLUMN in origin_stats.columns:
        # a failed origin is never pooled, also when the caller did not draw a common sample first;
        # it leaves whole, all lead days, so the 72 h level does not pool unequal origin sets
        failed = failed_sample_keys(origin_stats, keys + ["origin"])
        origin_stats = without_keys(origin_stats, failed)
    if origin_stats.empty:
        return pd.DataFrame(columns=keys + ["lead_day"] + METRIC_COLUMNS + ["n_hours", "n_origins"])
    pooled = origin_stats.groupby(keys + ["lead_day"], observed=True, sort=True).agg(
        n_hours=("n_hours", "sum"), n_origins=("origin", "nunique"), sum_abs_error=("sum_abs_error", "sum"),
        sum_squared_error=("sum_squared_error", "sum"), sum_error=("sum_error", "sum"),
        sum_truth=("sum_truth", "sum"), sum_squared_truth=("sum_squared_truth", "sum"),
    ).reset_index()
    pooled = pooled.merge(denominators[["community_id", "target", "denominator", "in_sample_mean"]],
                          on=["community_id", "target"], how="left", validate="many_to_one")
    missing = pooled.denominator.isna()
    if missing.any():
        raise ValueError(f"no denominator for {pooled.loc[missing, ['community_id', 'target']].drop_duplicates().values.tolist()}")
    pooled = metrics_from_sums(pooled)
    pooled["lead_day"] = pooled.lead_day.astype(int).astype(str)
    columns = keys + ["lead_day"] + METRIC_COLUMNS + ["n_hours", "n_origins"]
    lead_day_table = pooled[columns]

    # The 72 h and 24-72 h rows pool the sufficient statistics and compute the metrics once. Taking
    # the mean of the per-lead-day metrics is exact for MAE and MASE at equal hour counts but wrong
    # for RMSE and badly wrong for R2, which is a ratio: on a cell with one low-variance lead day
    # the averaged R2 lies far below the pooled R2 over the same hours.
    levels = [lead_day_table]
    for level, members in LEVEL_MEMBERS.items():
        member_rows = pooled[pooled.lead_day.isin(members)]
        complete = member_rows.groupby(keys, observed=True).lead_day.nunique() == len(members)
        member_rows = member_rows.set_index(keys).loc[complete[complete].index].reset_index()
        aggregated = member_rows.groupby(keys, observed=True, sort=True).agg(
            n_hours=("n_hours", "sum"), n_origins=("n_origins", "max"),
            sum_abs_error=("sum_abs_error", "sum"), sum_squared_error=("sum_squared_error", "sum"),
            sum_error=("sum_error", "sum"), sum_truth=("sum_truth", "sum"),
            sum_squared_truth=("sum_squared_truth", "sum"),
            denominator=("denominator", "first"), in_sample_mean=("in_sample_mean", "first"),
        ).reset_index().assign(lead_day=level)
        levels.append(metrics_from_sums(aggregated)[columns])
    return pd.concat(levels, ignore_index=True)


def metrics_from_sums(frame: pd.DataFrame) -> pd.DataFrame:
    """MASE, MAE, RMSE, nRMSE, bias and R2 from the pooled sufficient statistics of a set of hours"""
    frame = frame.copy()
    frame["mae"] = frame.sum_abs_error / frame.n_hours
    frame["mase"] = frame.mae / frame.denominator
    frame["rmse"] = np.sqrt(frame.sum_squared_error / frame.n_hours)
    scale = frame.in_sample_mean.replace(0.0, np.nan)
    frame["nrmse"] = np.where(scale > 0, frame.rmse / scale, np.nan)
    frame["bias"] = frame.sum_error / frame.n_hours
    # pooled R2: one total sum of squares over all hours of the set, not a mean of per-origin R2
    total_sum_of_squares = frame.sum_squared_truth - frame.n_hours * (frame.sum_truth / frame.n_hours) ** 2
    frame["r2"] = np.where(total_sum_of_squares > 0, 1 - frame.sum_squared_error / total_sum_of_squares, np.nan)
    return frame


def seed_mean(scores: pd.DataFrame) -> pd.DataFrame:
    """The cell value is the arithmetic mean of the per-seed MASEs, the seed SD a column"""
    keys = [key for key in cell_keys(scores) if key != "seed"] + ["lead_day"]
    aggregated = scores.groupby(keys, observed=True, sort=True).agg(
        **{metric: (metric, "mean") for metric in METRIC_COLUMNS},
        mase_seed_sd=("mase", lambda values: values.std(ddof=1) if len(values) > 1 else np.nan),
        n_seeds=("seed", "nunique"), n_hours=("n_hours", "max"), n_origins=("n_origins", "max"),
    ).reset_index()
    return aggregated


def drop_degenerate_communities(scores: pd.DataFrame, value_column: str = "mase") -> pd.DataFrame:
    """A community whose value is 0, negative or non-finite has no log and leaves the contrast, by name"""
    values = pd.to_numeric(scores[value_column], errors="coerce").to_numpy(dtype=float)
    degenerate = ~np.isfinite(values) | (values <= 0)
    if degenerate.any():
        columns = [key for key in cell_keys(scores) if key in scores.columns] + ["lead_day"]
        for _, row in scores.loc[degenerate, [c for c in columns if c in scores.columns]].drop_duplicates().iterrows():
            LOGGER.warning("degenerate %s for %s: the community leaves every contrast on this cell",
                           value_column, row.to_dict())
    return scores.loc[~degenerate].reset_index(drop=True)


def failed_cell_shares(prediction_frames) -> pd.DataFrame:
    """Share of cells the grid driver flagged `failed`, per (target, arm); empty when no table carries the column.

    The 5 % rule counts cells. Since a failed origin leaves every arm of the
    contrast, what a failure costs is the origins, so their share is reported next to it:
    `failed_origin_share` = failed (cell, origin) pairs over all (cell, origin) pairs of the arm.
    """
    frames = [prediction_frames] if isinstance(prediction_frames, pd.DataFrame) else list(prediction_frames)
    origins = []
    for frame in frames:
        if FAILED_COLUMN not in frame.columns:
            continue
        columns = [key for key in CELL_KEYS if key in frame.columns]
        piece = frame[columns + ["origin", FAILED_COLUMN]].copy()
        if piece[FAILED_COLUMN].isna().any():
            LOGGER.warning("%d rows carry no `%s` flag (table without provenance columns) and count as healthy",
                           int(piece[FAILED_COLUMN].isna().sum()), FAILED_COLUMN)
        piece[FAILED_COLUMN] = piece[FAILED_COLUMN].fillna(False).astype(bool)
        origins.append(piece.groupby(columns + ["origin"], observed=True)[FAILED_COLUMN].max().reset_index())
    if not origins:
        return pd.DataFrame(columns=["target", "arm", "n_cells", "n_failed", "failed_share",
                                     "n_origins", "n_failed_origins", "failed_origin_share"])
    origins = pd.concat(origins, ignore_index=True)
    cell_columns = [key for key in CELL_KEYS if key in origins.columns]
    origins = origins.groupby(cell_columns + ["origin"], observed=True)[FAILED_COLUMN].max().reset_index()
    cells = origins.groupby(cell_columns, observed=True)[FAILED_COLUMN].max().reset_index()
    shares = cells.groupby(["target", "arm"], observed=True)[FAILED_COLUMN].agg(
        n_cells="size", n_failed="sum").reset_index()
    shares["failed_share"] = shares.n_failed / shares.n_cells
    origin_shares = origins.groupby(["target", "arm"], observed=True)[FAILED_COLUMN].agg(
        n_origins="size", n_failed_origins="sum").reset_index()
    shares = shares.merge(origin_shares, on=["target", "arm"], how="left")
    shares["failed_origin_share"] = shares.n_failed_origins / shares.n_origins
    return shares


def arms_over_failure_threshold(shares: pd.DataFrame, target: str,
                                threshold: float = MAX_FAILED_CELL_SHARE) -> list[str]:
    """Arms of `target` whose failed-cell share exceeds `threshold`; each one is logged as leaving the roster family"""
    if shares.empty:
        return []
    on_target = shares[shares.target == target]
    leaving = sorted(on_target.loc[on_target.failed_share > threshold, "arm"].tolist())
    for arm in leaving:
        row = on_target[on_target.arm == arm].iloc[0]
        LOGGER.warning("arm %s leaves the %s roster family: %d of %d cells failed (%.1f %% > %.1f %%)",
                       arm, target, int(row.n_failed), int(row.n_cells), 100 * row.failed_share, 100 * threshold)
    return leaving


def geometric_mean_with_count(values, weights=None) -> tuple[float, int]:
    """The geometric mean and the number of values behind it.

    Non-positive and non-finite values have no log and are left out. That is the right behaviour -
    one bad nRMSE should not blank the column for every community - but it changes the n of the
    reported cell, so callers that report an n take it from here.
    """
    values = np.asarray(values, dtype=float)
    usable = np.isfinite(values) & (values > 0)
    if not usable.any():
        return np.nan, 0
    if not usable.all():
        LOGGER.warning("geometric mean over %d values: %d are non-positive or non-finite and are "
                       "left out", len(values), int((~usable).sum()))
    kept = values[usable]
    if weights is None:
        return float(np.exp(np.mean(np.log(kept)))), int(usable.sum())
    weights = np.asarray(weights, dtype=float)[usable]
    return float(np.exp(np.sum(weights * np.log(kept)) / weights.sum())), int(usable.sum())


def geometric_mean(values, weights=None) -> float:
    """`geometric_mean_with_count` without the count"""
    return geometric_mean_with_count(values, weights)[0]


def aggregate_across_communities(scores: pd.DataFrame, weights: pd.Series | None = None) -> pd.DataFrame:
    """Equal-weight geometric mean of MASE (and nRMSE) over communities per (target, arm, tier, window, lead day)

    `weights` is an optional Series indexed by community_id; without it every community weighs the same.
    """
    scores = drop_degenerate_communities(scores)
    keys = ["target", "arm", "tier", "window", "lead_day"]
    if NORMALISATION_COLUMN in scores.columns:
        keys.insert(4, NORMALISATION_COLUMN)
    if ALIAS_COLUMN in scores.columns:
        keys.append(ALIAS_COLUMN)
    if "seed" in scores.columns:
        keys = keys + ["seed"]

    def aggregate(group):
        group_weights = None if weights is None else weights.reindex(group.community_id).to_numpy()
        log_mase = np.log(group.mase.to_numpy(dtype=float))
        return pd.Series(dict(
            mase_geomean=geometric_mean(group.mase, group_weights),
            mase_log_sd=float(np.std(log_mase, ddof=1)) if len(log_mase) > 1 else np.nan,
            **dict(zip(("nrmse_geomean", "n_communities_nrmse"),
                       geometric_mean_with_count(group.nrmse, group_weights))),
            # median, not mean: R2 is a ratio and goes strongly negative on low-variance windows,
            # so an average over communities is decided by its worst member
            r2_median=float(group.r2.median()),
            n_communities=int(group.community_id.nunique()),
        ))

    aggregated = scores.groupby(keys, observed=True, sort=True).apply(aggregate, include_groups=False).reset_index()
    return aggregated.astype({"n_communities": int})
