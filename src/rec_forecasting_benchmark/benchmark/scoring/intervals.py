"""Four interval methods for the mean of the community log ratios d_c (`METHODS`).

Two robustness variants of `two_way` (moving block over calendar weeks, `ROBUSTNESS_METHODS`) and the
metrics mase, mae and rmse (`METRICS`) are selected by keyword arguments.

`block_percentile` is `inference.cluster_bootstrap_ci`, `t` the Student interval over communities,
`bca` the bias-corrected and accelerated bootstrap over weather blocks, `two_way` the primary: a
bootstrap that resamples weather blocks and calendar weeks together. The block-only intervals treat
the weeks of the evaluation as fixed, so a weather regime shared by every community in a few weeks
does not widen them; the two-way draw does.

All functions here return log-scale limits; `inference` and the entrypoint exponentiate.
"""

import datetime
import logging
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from rec_forecasting_benchmark.benchmark.scoring import inference, scoring

LOGGER = logging.getLogger("benchmark.scoring.intervals")

METHODS = ("block_percentile", "t", "bca", "two_way")
ROBUSTNESS_METHODS = ("two_way_mbb4", "two_way_mbb8")
ALL_METHODS = METHODS + ROBUSTNESS_METHODS
METRICS = inference.METRICS
PRIMARY_METHOD = "two_way"
BCA_MIN_BLOCKS = 3
BCA_STABLE_BLOCKS = 5
LEAD_DAY_COUNT = len(scoring.LEAD_DAYS)


def level_days(level: str) -> list[int]:
    """Zero-based lead-day positions a level averages over"""
    members = scoring.LEVEL_MEMBERS.get(level, (level,))
    return [int(day) - 1 for day in members]


def t_interval_log(d, confidence: float = inference.CONFIDENCE) -> tuple[float, float]:
    """mean(d) +- t_{(1+confidence)/2, n-1} * sd(d) / sqrt(n) over communities"""
    d = np.asarray(d, dtype=float)
    if len(d) < 2:
        return np.nan, np.nan
    half_width = (stats.t.ppf(0.5 + confidence / 2.0, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return float(d.mean() - half_width), float(d.mean() + half_width)


def counts_per_draw(draws: np.ndarray, categories: int) -> np.ndarray:
    """(n_draws, n_picked) indices -> (n_draws, categories) multiplicities"""
    n_draws = draws.shape[0]
    offsets = (np.arange(n_draws) * categories)[:, None]
    return np.bincount((draws + offsets).ravel(), minlength=n_draws * categories).reshape(n_draws, categories)


def bca_interval_log(d, block_ids, n_resamples: int, seed: int,
                     confidence: float = inference.CONFIDENCE) -> tuple[float, float]:
    """BCa over weather blocks: z0 from the share of block resamples below mean(d), the acceleration
    from the jackknife that leaves one block out. NaN below `BCA_MIN_BLOCKS` blocks."""
    d = np.asarray(d, dtype=float)
    labels, index = np.unique(np.asarray(block_ids), return_inverse=True)
    n_blocks = len(labels)
    if n_blocks < BCA_MIN_BLOCKS or len(d) == 0:
        return np.nan, np.nan
    if n_blocks < BCA_STABLE_BLOCKS:
        LOGGER.warning("BCa over %d blocks: the jackknife acceleration rests on fewer than %d blocks and is "
                       "unstable", n_blocks, BCA_STABLE_BLOCKS)
    block_sums = np.bincount(index, weights=d, minlength=n_blocks)
    block_sizes = np.bincount(index, minlength=n_blocks).astype(float)
    rng = np.random.default_rng(seed)
    counts = counts_per_draw(rng.integers(0, n_blocks, size=(n_resamples, n_blocks)), n_blocks)
    resampled = (counts @ block_sums) / (counts @ block_sizes)
    point = float(d.mean())
    share_below = np.clip(np.mean(resampled < point), 0.5 / n_resamples, 1.0 - 0.5 / n_resamples)
    bias_correction = stats.norm.ppf(share_below)
    leave_one_out = (block_sums.sum() - block_sums) / (block_sizes.sum() - block_sizes)
    centred = leave_one_out.mean() - leave_one_out
    spread = 6.0 * float(np.sum(centred ** 2)) ** 1.5
    acceleration = float(np.sum(centred ** 3)) / spread if spread > 0 else 0.0
    tail = (1.0 - confidence) / 2.0
    limits = []
    for quantile in (tail, 1.0 - tail):
        z = bias_correction + stats.norm.ppf(quantile)
        denominator = 1.0 - acceleration * z
        limits.append(stats.norm.cdf(bias_correction + z / denominator) if denominator > 0 else np.nan)
    if not np.all(np.isfinite(limits)):
        return np.nan, np.nan
    low, high = np.quantile(resampled, limits)
    return float(low), float(high)


def block_percentile_interval_log(d, block_ids, seed: int,
                                  confidence: float = inference.CONFIDENCE) -> tuple[float, float]:
    """Log-scale limits of `inference.cluster_bootstrap_ci` (resampling whole weather blocks)"""
    result = inference.cluster_bootstrap_ci(d, block_ids, seed=seed, confidence=confidence)
    return result["ci_low"], result["ci_high"]


def method_week_scheme(method: str) -> tuple[str, int | None]:
    """The week resampling scheme of a two-way method: `("iid", None)` or `("moving_block", L)`"""
    if method == "two_way":
        return "iid", None
    if method in ROBUSTNESS_METHODS:
        return "moving_block", int(method.removeprefix("two_way_mbb"))
    raise ValueError(f"method {method!r} has no week scheme; choose from {['two_way', *ROBUSTNESS_METHODS]}")


def draw_counts(n_blocks: int, n_weeks: int, n_resamples: int, seed: int, week_scheme: str = "iid",
                block_length: int | None = None, week_positions=None) -> tuple[np.ndarray, np.ndarray]:
    """Multiplicities of the weather blocks (n_resamples, n_blocks) and of the weeks (n_resamples, n_weeks).

    Blocks are drawn first from `default_rng(seed)`, so every week scheme sees the same block draws.
    `iid` draws `n_weeks` weeks with replacement. `moving_block` draws `ceil(n_cal / L)` start positions
    on the calendar span `n_cal = max(week_positions) + 1`, covers `L` consecutive calendar weeks from
    each, cuts to the first `n_cal` weeks and counts per calendar week; the counts of the weeks present
    are read off at `week_positions`. Fewer than `L` calendar weeks give NaN week counts and a warning.
    """
    rng = np.random.default_rng(seed)
    block_counts = counts_per_draw(rng.integers(0, n_blocks, size=(n_resamples, n_blocks)), n_blocks)
    if week_scheme == "iid":
        return block_counts, counts_per_draw(rng.integers(0, n_weeks, size=(n_resamples, n_weeks)), n_weeks)
    if week_scheme != "moving_block":
        raise ValueError(f"unknown week scheme {week_scheme!r}; choose from ['iid', 'moving_block']")
    if block_length is None or block_length < 1 or week_positions is None:
        raise ValueError("the moving-block week scheme needs block_length >= 1 and week_positions")
    positions = np.asarray(week_positions, dtype=int)
    calendar_weeks = int(positions.max()) + 1
    if calendar_weeks < block_length:
        LOGGER.warning("moving block of %d weeks over a span of %d calendar weeks: no draw is possible, the "
                       "interval is undefined", block_length, calendar_weeks)
        return block_counts, np.full((n_resamples, n_weeks), np.nan)
    blocks_per_resample = math.ceil(calendar_weeks / block_length)
    starts = rng.integers(0, calendar_weeks - block_length + 1, size=(n_resamples, blocks_per_resample))
    covered = (starts[..., None] + np.arange(block_length)).reshape(n_resamples, -1)[:, :calendar_weeks]
    return block_counts, np.ascontiguousarray(counts_per_draw(covered, calendar_weeks)[:, positions])


def joint_draw_counts(block_keys_union, week_labels_union, n_resamples: int, seed: int, week_scheme: str = "iid",
                      block_length: int | None = None, week_positions_union=None) -> tuple[np.ndarray, np.ndarray]:
    """One draw over the union of weather blocks and ISO weeks of several readings, shared by all of them.

    `block_keys_union` and `week_labels_union` list every block key and week label once; the columns of the
    result follow their order, and a reading takes its columns with `union_columns`. `week_positions_union`
    gives the calendar position of each union week (as `draw_counts` takes `week_positions`) and is
    required for `moving_block`. On one reading the result equals `draw_counts` of that reading.
    """
    for name, values in (("block_keys_union", block_keys_union), ("week_labels_union", week_labels_union)):
        if len(np.unique(np.asarray(values))) != len(values):
            raise ValueError(f"{name} holds duplicate entries; list each member of the union once")
    if week_positions_union is not None and len(week_positions_union) != len(week_labels_union):
        raise ValueError("week_positions_union needs one position per union week")
    if week_positions_union is not None and len(week_positions_union) and np.min(week_positions_union) < 0:
        raise ValueError("week_positions_union must be non-negative")
    return draw_counts(len(block_keys_union), len(week_labels_union), n_resamples, seed, week_scheme, block_length,
                       week_positions_union)


def union_columns(union, members) -> np.ndarray:
    """Column positions of `members` (block keys or week labels) in the `union` of a joint draw"""
    union = np.asarray(union)
    members = np.asarray(members)
    position_of = {value: position for position, value in enumerate(union.tolist())}
    missing = [value for value in members.tolist() if value not in position_of]
    if missing:
        raise ValueError(f"{missing} not in the union of the joint draw")
    return np.array([position_of[value] for value in members.tolist()], dtype=int)


class SupTBand(NamedTuple):
    lower: np.ndarray
    upper: np.ndarray
    critical: float
    used: np.ndarray
    n_draws_used: int
    n_draws_dropped: int


def sup_t_band_detailed(estimates_log: np.ndarray, draws_log: np.ndarray,
                        confidence: float = inference.CONFIDENCE) -> SupTBand:
    """Simultaneous band over m readings from their joint bootstrap draws, log scale, with the readings it used.

    `draws_log` is (m, n_resamples), column b holding all readings of draw b. se_i is the standard deviation
    (ddof=1) of reading i over the draws, t_b = max_i |draw_ib - estimate_i| / se_i, the critical value c the
    `confidence` quantile of t_b, the band estimate_i -+ c * se_i. The quantile uses method="higher": the
    next-higher draw value, marginally more conservative. A reading with a non-finite estimate, fewer than two
    finite draws or no spread over its own finite draws is excluded before any draw is dropped: its limits are
    NaN, `used` is False for it, it neither enters the maximum nor costs the others draws, and the exclusion
    is logged. Among the used readings, draws in which any of them is not finite are left out, counted in
    `n_draws_dropped` and logged; a reading that has no spread left over the remaining draws is excluded as
    well; c comes from the used readings alone and from `n_draws_used` draws.
    """
    estimates = np.asarray(estimates_log, dtype=float)
    draws = np.asarray(draws_log, dtype=float)
    if estimates.ndim != 1:
        raise ValueError(f"estimates_log must be 1-dimensional; got shape {estimates.shape}")
    if draws.ndim != 2 or draws.shape[0] != len(estimates):
        raise ValueError(f"draws_log must be ({len(estimates)}, n_resamples); got {draws.shape}")
    finite_draws = np.isfinite(draws)
    own_lowest = np.where(finite_draws, draws, np.inf).min(axis=1)
    own_highest = np.where(finite_draws, draws, -np.inf).max(axis=1)
    used = np.isfinite(estimates) & (finite_draws.sum(axis=1) >= 2) & (own_highest > own_lowest)
    complete_draws = np.isfinite(draws[used]).all(axis=0)
    kept = draws[used][:, complete_draws]
    if kept.shape[1] >= 2:
        spread = np.ptp(kept, axis=1) > 0
        used[np.flatnonzero(used)[~spread]] = False
        kept = kept[spread]
    if kept.shape[1] < 2 or not used.any():
        used[:] = False
        nan = np.full(len(estimates), np.nan)
        LOGGER.warning("sup-t band: no usable reading; all %d readings excluded", len(estimates))
        return SupTBand(nan, nan.copy(), float("nan"), used, 0, draws.shape[1])
    if not used.all():
        LOGGER.warning("sup-t band: %d of %d readings excluded (non-finite estimate, fewer than two finite draws "
                       "or no spread): positions %s; c is computed from the other %d", int((~used).sum()),
                       len(estimates), np.flatnonzero(~used).tolist(), int(used.sum()))
    n_draws_dropped = int(draws.shape[1] - kept.shape[1])
    if n_draws_dropped:
        LOGGER.warning("sup-t band: %d of %d draws dropped (a used reading is not finite in them); c is computed "
                       "from the other %d", n_draws_dropped, draws.shape[1], kept.shape[1])
    standard_error = kept.std(axis=1, ddof=1)
    deviations = np.abs(kept - estimates[used, None]) / standard_error[:, None]
    critical = float(np.quantile(deviations.max(axis=0), confidence, method="higher"))
    half_width = np.full(len(estimates), np.nan)
    half_width[used] = critical * standard_error
    return SupTBand(estimates - half_width, estimates + half_width, critical, used, int(kept.shape[1]),
                   n_draws_dropped)


def two_way_statistic(side_a: tuple[np.ndarray, np.ndarray], side_b: tuple[np.ndarray, np.ndarray],
                      block_index: np.ndarray, days_a: list[int], days_b: list[int],
                      block_counts: np.ndarray, week_counts: np.ndarray,
                      metric: str = "mase") -> tuple[np.ndarray, int]:
    """Mean over drawn communities of log metric_a - log metric_b, once per resample, for given draws.

    A side is `(error_sum, n_hours)`, both shaped (communities, seeds, weeks, lead days); the error sum
    is the sum of absolute errors for mase and mae, of squared errors for rmse. mase and mae: per lead
    day sum(m_w * error) / sum(m_w * hours), mean over the level's days, mean over seeds, log. rmse: per
    seed sqrt(sum over days and weeks of m_w * SSE / sum of m_w * hours), pooled over the level's days
    like `scoring.pool_scores`, then the mean over seeds, then log. A community without hours in the
    drawn weeks has no value in that resample and leaves it; the second return value counts those
    (resample, drawn community) cases.
    """
    inference.check_metric(metric)
    if np.isnan(week_counts).any():
        return np.full(week_counts.shape[0], np.nan), 0
    weights = week_counts.astype(float)

    def log_metric(side: tuple[np.ndarray, np.ndarray], days: list[int]) -> np.ndarray:
        error_sum, hours = side
        if metric == "rmse":
            weighted_error = np.einsum("ckwd,rw->ckr", error_sum[..., days], weights)
            weighted_hours = np.einsum("ckwd,rw->ckr", hours[..., days], weights)
            with np.errstate(divide="ignore", invalid="ignore"):
                rmse = np.where(weighted_hours > 0, np.sqrt(weighted_error / weighted_hours), np.nan)
                return np.log(rmse.mean(axis=1))
        weighted_error = np.einsum("ckwd,rw->ckdr", error_sum[..., days], weights)
        weighted_hours = np.einsum("ckwd,rw->ckdr", hours[..., days], weights)
        with np.errstate(divide="ignore", invalid="ignore"):
            mae = np.where(weighted_hours > 0, weighted_error / weighted_hours, np.nan)
            return np.log(mae.mean(axis=2).mean(axis=1))

    difference = log_metric(side_a, days_a) - log_metric(side_b, days_b)
    drawn = block_counts[:, block_index].T.astype(float)
    usable = np.isfinite(difference)
    weight = np.where(usable, drawn, 0.0)
    total = weight.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(total > 0, (np.where(usable, difference, 0.0) * weight).sum(axis=0) / total, np.nan)
    dropped = int(np.sum((drawn > 0) & ~usable))
    return means, dropped


def two_way_resample_means(side_a: tuple[np.ndarray, np.ndarray], side_b: tuple[np.ndarray, np.ndarray],
                           block_index: np.ndarray, days_a: list[int], days_b: list[int],
                           n_resamples: int, seed: int, *, metric: str = "mase", week_scheme: str = "iid",
                           block_length: int | None = None, week_positions=None) -> tuple[np.ndarray, int]:
    """Mean over drawn communities of log metric_a - log metric_b, once per resample.

    Each resample draws the blocks with replacement and, independently, the weeks: as many as the
    sample has, with replacement (`iid`), or in moving blocks of `block_length` calendar weeks
    (`moving_block`, see `draw_counts`). Community c enters with the multiplicity of its block; the
    week multiplicities weight the sums of every community and both sides alike (paired).
    """
    n_blocks = int(block_index.max()) + 1
    n_weeks = side_a[0].shape[2]
    block_counts, week_counts = draw_counts(n_blocks, n_weeks, n_resamples, seed, week_scheme, block_length,
                                            week_positions)
    return two_way_statistic(side_a, side_b, block_index, days_a, days_b, block_counts, week_counts, metric)


def two_way_interval_log(side_a, side_b, block_index, days_a, days_b, n_resamples: int, seed: int,
                         confidence: float = inference.CONFIDENCE, *, metric: str = "mase",
                         week_scheme: str = "iid", block_length: int | None = None, week_positions=None,
                         return_means: bool = False) -> dict:
    """Percentile interval (log scale) of the two-way resample means of `two_way_resample_means`.

    Args:
        side_a: `(error_sum, n_hours)` of side a, both shaped (communities, seeds, weeks, lead days).
        side_b: the same for side b.
        block_index: weather-block position of each community (length = communities).
        days_a: zero-based lead-day positions of side a's level (`level_days`).
        days_b: the same for side b.
        week_scheme: `iid` or `moving_block` (with `block_length` calendar weeks).
        return_means: also return the per-resample means under `means`.

    Returns:
        Dict with `ci_low`, `ci_high` (log scale), `n_dropped_community_draws`, `n_empty_resamples` and, with
        `return_means`, `means`.
    """
    means, dropped = two_way_resample_means(side_a, side_b, block_index, days_a, days_b, n_resamples, seed,
                                            metric=metric, week_scheme=week_scheme, block_length=block_length,
                                            week_positions=week_positions)
    finite = means[np.isfinite(means)]
    tail = (1.0 - confidence) / 2.0
    low, high = (np.quantile(finite, [tail, 1.0 - tail]) if len(finite) else (np.nan, np.nan))
    result = dict(ci_low=float(low), ci_high=float(high), n_dropped_community_draws=dropped,
                  n_empty_resamples=int(n_resamples - len(finite)))
    if return_means:
        result["means"] = means
    return result


@dataclass
class ContrastSpec:
    """One row of an estimate table: which cells it contrasts, over which communities, at which levels"""
    key: dict
    target: str
    d: pd.Series
    cell_a: tuple[str, str]
    cell_b: tuple[str, str]
    level_a: str
    level_b: str
    metric: str = "mase"


def contrast_specs(family: pd.DataFrame, arms: list[str], targets, control_arm: str, tiers: list[str],
                   roster_level: str = inference.LEVEL_24_72H,
                   weather_levels=(inference.LEVEL_24_72H, inference.LEVEL_72H),
                   metric: str = "mase", roster_tiers: list[str] | None = None,
                   profile_arms: list[str] | None = None) -> dict[str, list[ContrastSpec]]:
    """The contrasts behind `weather_cost_table`, `roster_table` and `lead_day_profile`, row for row,
    built from the same helpers so the community set of an interval is the one of its point estimate.

    `roster_tiers` (default: the forecast tier) and `profile_arms` (default: the control) name the tiers
    of the roster and the arms of the lead-day profile."""
    inference.check_metric(metric)
    roster_tiers = [inference.FORECAST_TIER] if roster_tiers is None else list(roster_tiers)
    profile_arms = [control_arm] if profile_arms is None else list(profile_arms)
    specs = dict(weather_cost=[], roster=[], lead_day_profile=[])
    for target in targets:
        for arm in arms:
            for level in weather_levels:
                d = inference._tier_log_difference(family, target, arm, level, metric=metric)
                if len(d):
                    specs["weather_cost"].append(ContrastSpec(
                        dict(target=target, arm=arm, lead_day=level), target, d,
                        (arm, inference.FORECAST_TIER), (arm, inference.ANALYSIS_TIER), level, level, metric))
        for roster_tier in roster_tiers:
            cells = inference._slice(family, target=target, tier=roster_tier, lead_day=roster_level)
            for arm in sorted(cells.arm.unique()):
                if arm == control_arm:
                    continue
                d = inference.paired_log_differences(cells, arm, control_arm, metric)
                if len(d):
                    specs["roster"].append(ContrastSpec(
                        dict(target=target, arm=arm, tier=roster_tier), target, d, (arm, roster_tier),
                        (control_arm, roster_tier), roster_level, roster_level, metric))
        for profile_arm in profile_arms:
            for tier in tiers:
                profile_cells = inference._slice(family, target=target, arm=profile_arm, tier=tier)
                by_community = inference.unique_pivot(scoring.drop_degenerate_communities(profile_cells, metric),
                                                "community_id", "lead_day", metric)
                for later, base in inference.lead_day_pairs(scoring.LEAD_DAYS):
                    if later not in by_community.columns or base not in by_community.columns:
                        continue
                    paired = by_community[[later, base]].dropna()
                    d = (np.log(paired[later]) - np.log(paired[base])).rename("d")
                    specs["lead_day_profile"].append(ContrastSpec(
                        dict(target=target, arm=profile_arm, tier=tier, contrast=f"lead day {later} vs {base}"),
                        target, d, (profile_arm, tier), (profile_arm, tier), later, base, metric))
    return specs


class WeekSums:
    """Sums of absolute errors, squared errors and hours per (community, cell, seed, ISO week, lead day) of one
    target's sample. `week_positions` places each ISO week on the calendar, counted from the first week's Monday."""

    def __init__(self, origin_stats: pd.DataFrame):
        stats_frame = origin_stats
        if scoring.FAILED_HOURS_COLUMN in stats_frame.columns:
            failed = scoring.failed_sample_keys(stats_frame, scoring.cell_keys(stats_frame) + ["origin"])
            stats_frame = scoring.without_keys(stats_frame, failed)
        local = pd.DatetimeIndex(stats_frame.origin).tz_convert(scoring.LOCAL_TIMEZONE)
        iso = local.isocalendar()
        week_label = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()
        self.weeks, week_index = np.unique(week_label, return_inverse=True)
        mondays = [datetime.date.fromisocalendar(int(label) // 100, int(label) % 100, 1) for label in self.weeks]
        self.week_positions = np.array([(monday - mondays[0]).days // 7 for monday in mondays], dtype=int)
        stats_frame = stats_frame.assign(week_index=week_index, day_index=stats_frame.lead_day.astype(int) - 1)
        self.cells: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self.squared_cells: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        has_squared = "sum_squared_error" in stats_frame.columns
        for (community_id, arm, tier), group in stats_frame.groupby(["community_id", "arm", "tier"], observed=True):
            seeds = np.sort(group.seed.unique())
            abs_error = np.zeros((len(seeds), len(self.weeks), LEAD_DAY_COUNT))
            hours = np.zeros_like(abs_error)
            seed_position = np.searchsorted(seeds, group.seed.to_numpy())
            np.add.at(abs_error, (seed_position, group.week_index.to_numpy(), group.day_index.to_numpy()),
                      group.sum_abs_error.to_numpy(dtype=float))
            np.add.at(hours, (seed_position, group.week_index.to_numpy(), group.day_index.to_numpy()),
                      group.n_hours.to_numpy(dtype=float))
            self.cells[(int(community_id), arm, tier)] = (abs_error, hours)
            if has_squared:
                squared_error = np.zeros_like(abs_error)
                np.add.at(squared_error, (seed_position, group.week_index.to_numpy(), group.day_index.to_numpy()),
                          group.sum_squared_error.to_numpy(dtype=float))
                self.squared_cells[(int(community_id), arm, tier)] = (squared_error, hours)

    def side(self, communities, cell: tuple[str, str], metric: str = "mase") -> tuple[np.ndarray, np.ndarray]:
        """(error sums for the metric, hours), each (communities, seeds, weeks, lead days)"""
        inference.check_metric(metric)
        arm, tier = cell
        if metric == "rmse" and not self.squared_cells:
            raise ValueError("the origin statistics carry no sum_squared_error, so no rmse interval is defined")
        source = self.squared_cells if metric == "rmse" else self.cells
        pieces = [source[(int(community), arm, tier)] for community in communities]
        seeds = {piece[0].shape[0] for piece in pieces}
        if len(seeds) != 1:
            raise ValueError(f"cell {cell} has unequal seed counts across communities: {sorted(seeds)}")
        return np.stack([piece[0] for piece in pieces]), np.stack([piece[1] for piece in pieces])


def interval_columns(table: pd.DataFrame, specs: list[ContrastSpec], block_ids, methods, n_resamples: int,
                     seed: int, week_sums_by_target: dict[str, WeekSums]) -> pd.DataFrame:
    """`table` plus ci_low_<m> / ci_high_<m> per method (ratio scale); ci_low / ci_high = the primary.

    Rows without a contrast (not applicable) get NaN. `table` keeps its point estimates untouched.

    Args:
        table: an estimate table (`weather_cost_table`, `roster_table` or `lead_day_profile` output).
        specs: the contrast behind each row (`contrast_specs`), matched to its row by `ContrastSpec.key`.
        block_ids: weather block per community_id.
        methods: interval methods, a subset of `ALL_METHODS`; the primary is `two_way` when listed, else the first.
        week_sums_by_target: per target the per-week sufficient statistics the two-way methods resample.

    Raises:
        ValueError: an unknown method, or a spec whose key matches not exactly one row.
    """
    methods = list(methods)
    unknown = sorted(set(methods) - set(ALL_METHODS))
    if unknown:
        raise ValueError(f"unknown interval methods {unknown}; choose from {list(ALL_METHODS)}")
    table = table.copy()
    for method in ALL_METHODS:
        if method in methods:
            table[f"ci_low_{method}"] = np.nan
            table[f"ci_high_{method}"] = np.nan
    if "two_way" in methods:
        table["two_way_dropped_community_draws"] = 0
    for method in ROBUSTNESS_METHODS:
        if method in methods:
            table[f"{method}_dropped_community_draws"] = 0
    for spec in specs:
        mask = np.ones(len(table), dtype=bool)
        for column, value in spec.key.items():
            mask &= (table[column] == value).to_numpy()
        if mask.sum() != 1:
            raise ValueError(f"contrast {spec.key} matches {int(mask.sum())} rows of the table")
        position = np.flatnonzero(mask)[0]
        values = spec.d.to_numpy(dtype=float)
        blocks = inference._blocks_for(spec.d, block_ids)
        limits = {}
        if "block_percentile" in methods:
            limits["block_percentile"] = block_percentile_interval_log(values, blocks, seed)
        if "t" in methods:
            limits["t"] = t_interval_log(values)
        if "bca" in methods:
            limits["bca"] = bca_interval_log(values, blocks, n_resamples, seed)
        for method in ("two_way", *ROBUSTNESS_METHODS):
            if method not in methods:
                continue
            _, block_index = np.unique(blocks, return_inverse=True)
            sums = week_sums_by_target[spec.target]
            week_scheme, block_length = method_week_scheme(method)
            two_way = two_way_interval_log(sums.side(spec.d.index, spec.cell_a, spec.metric),
                                           sums.side(spec.d.index, spec.cell_b, spec.metric),
                                           block_index, level_days(spec.level_a), level_days(spec.level_b),
                                           n_resamples, seed, metric=spec.metric, week_scheme=week_scheme,
                                           block_length=block_length, week_positions=sums.week_positions)
            limits[method] = (two_way["ci_low"], two_way["ci_high"])
            table.iloc[position, table.columns.get_loc(f"{method}_dropped_community_draws")] = (
                two_way["n_dropped_community_draws"])
        for method, (low, high) in limits.items():
            table.iloc[position, table.columns.get_loc(f"ci_low_{method}")] = np.exp(low)
            table.iloc[position, table.columns.get_loc(f"ci_high_{method}")] = np.exp(high)
    primary = PRIMARY_METHOD if PRIMARY_METHOD in methods else methods[0]
    table["ci_low"] = table[f"ci_low_{primary}"]
    table["ci_high"] = table[f"ci_high_{primary}"]
    table["interval_primary"] = primary
    return table
