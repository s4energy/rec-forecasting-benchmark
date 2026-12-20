"""Effect estimates of the benchmark.

Effect sizes, no hypothesis tests. Unit: the community. Every contrast is a paired log-MASE difference d_c over the
communities scored on both sides, summarised by the geometric-mean ratio exp(mean d_c), a bootstrap interval over
weather blocks (`intervals.interval_columns` adds the two-way interval over weather blocks and weeks, the primary
interval) and the number of communities in which the effect points the same way.

The cluster bootstrap resamples weather blocks, not communities, because neighbouring communities see the same
weather. With few blocks the intervals can undercover; `simulate_interval_coverage.py` measures their coverage, and
`share_same_sign` is reported next to them.
"""

import logging
import math

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring.scoring import (ALIAS_COLUMN, NORMALISATION_COLUMN,
                                                                 PER_METER_NORMALISATION, RAW_NORMALISATION,
                                                                 drop_degenerate_communities)

LOGGER = logging.getLogger("benchmark.scoring.inference")

# relevance margin: a ratio within +/- this of 1 is flagged `within_relevance_margin`, and
# `night_mask.tost_verdict` uses it as its equivalence margin; a reporting convention, never a null hypothesis
RELEVANCE_MARGIN = 0.05
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260919
CONFIDENCE = 0.95
# below this the mean has no sign, so `share_same_sign` has no meaning
ZERO_MEAN_TOLERANCE = 1e-12

# The control of every scoring ratio (`--control_arm` of the scoring entry points), the default of the tables below.
SCORING_CONTROL_ARM = "seasonal_naive_168"
# The reference arm of the contrasts of the interval coverage simulation (`simulate_interval_coverage.py`); not the
# scoring control.
COVERAGE_SIMULATION_REFERENCE_ARM = "xgboost"
ANALYSIS_TIER = "analysis"
FORECAST_TIER = "aifs"
LEVEL_72H = "72h"
LEVEL_24_72H = "24-72h"
ROSTER_WINDOW = "26w"
METRICS = ("mase", "mae", "rmse")


def check_metric(metric: str) -> str:
    """Returns `metric` if it is one of `METRICS`, else raises ValueError."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {list(METRICS)}")
    return metric


def _blocks_for(d: pd.Series, block_ids: pd.Series | dict | None) -> np.ndarray:
    """Weather block per community, in the order of `d`.

    A null block id would collapse into one pseudo-block through `np.unique`, silently merging
    unrelated communities, so it is refused here.
    """
    if block_ids is None:
        return d.index.to_numpy()
    lookup = pd.Series(block_ids)
    missing = d.index.difference(lookup.index)
    if len(missing):
        raise KeyError(f"no block id for communities {list(missing)}")
    blocks = lookup.reindex(d.index)
    if blocks.isna().any():
        raise ValueError(f"null weather block for communities {list(blocks[blocks.isna()].index)}")
    return blocks.to_numpy()


def cluster_bootstrap_ci(d, block_ids, n_resamples: int = BOOTSTRAP_RESAMPLES,
                         seed: int = BOOTSTRAP_SEED, confidence: float = CONFIDENCE) -> dict:
    """Percentile interval for mean(d), resampling whole weather blocks with replacement"""
    d = np.asarray(d, dtype=float)
    blocks = np.asarray(block_ids)
    if len(d) == 0:
        return dict(mean=np.nan, ci_low=np.nan, ci_high=np.nan, n_blocks=0)
    labels, index = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(index == position) for position in range(len(labels))]
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=float)
    for draw in range(n_resamples):
        picked = rng.integers(0, len(members), size=len(members))
        means[draw] = d[np.concatenate([members[position] for position in picked])].mean()
    tail = (1.0 - confidence) / 2.0
    return dict(mean=float(d.mean()), ci_low=float(np.quantile(means, tail)),
                ci_high=float(np.quantile(means, 1.0 - tail)), n_blocks=int(len(labels)))


def estimate(d: pd.Series, block_ids, seed: int = BOOTSTRAP_SEED) -> dict:
    """One contrast, summarised. `ratio` is the equal-weight geometric mean of MASE_a / MASE_b.

    `share_same_sign` is the fraction of communities on the same side as the mean. It is NaN, not 0.0, when the
    mean is (nearly) zero (`ZERO_MEAN_TOLERANCE`), where "the same side as the mean" has no meaning; a printed 0.0
    would read as maximal disagreement.

    Args:
        d: paired log ratios log(metric_a) - log(metric_b), indexed by community_id.
        block_ids: weather block per community_id (Series or dict); None makes every community its own block.
        seed: seed of the cluster bootstrap.

    Returns:
        Dict with `n_communities`, `n_blocks`, `mean_log_ratio`, `ratio`, `ci_low`, `ci_high` (ratio scale),
        `log_sd`, `median_ratio`, `n_same_sign`, `share_same_sign`; NaN fields for an empty `d`.

    Raises:
        ValueError: a non-finite value in `d`, or a null block id.
        KeyError: a community of `d` without a block id.
    """
    if len(d) == 0:
        return dict(n_communities=0, n_blocks=0, mean_log_ratio=np.nan, ratio=np.nan,
                    ci_low=np.nan, ci_high=np.nan, log_sd=np.nan, median_ratio=np.nan,
                    n_same_sign=0, share_same_sign=np.nan)
    blocks = _blocks_for(d, block_ids)
    values = d.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{int((~np.isfinite(values)).sum())} of {len(values)} paired log ratios are "
                         f"not finite, so the contrast is undefined; drop those communities by name "
                         f"first (offenders: {list(d.index[~np.isfinite(values)])[:5]})")
    bootstrap = cluster_bootstrap_ci(values, blocks, seed=seed)
    undefined = abs(bootstrap["mean"]) < ZERO_MEAN_TOLERANCE
    same_sign = (np.nan if undefined
                 else int(np.sum(np.sign(values) == np.sign(bootstrap["mean"]))))
    return dict(
        n_communities=int(len(d)),
        n_blocks=bootstrap["n_blocks"],
        mean_log_ratio=bootstrap["mean"],
        ratio=math.exp(bootstrap["mean"]),
        ci_low=math.exp(bootstrap["ci_low"]),
        ci_high=math.exp(bootstrap["ci_high"]),
        log_sd=float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
        median_ratio=math.exp(float(np.median(values))),
        n_same_sign=same_sign,
        share_same_sign=np.nan if undefined else same_sign / len(values),
    )


def _tier_log_difference(scores: pd.DataFrame, target: str, arm: str, level: str,
                         upper_tier: str = FORECAST_TIER, lower_tier: str = ANALYSIS_TIER,
                         metric: str = "mase") -> pd.Series:
    """log metric_upper_tier,c - log metric_lower_tier,c on one arm at one level (metric: mase, mae or rmse)"""
    check_metric(metric)
    if tier_contrast_is_aliased(scores, target, arm, level, upper_tier, lower_tier):
        LOGGER.warning("%s %s: the %s cell is an alias of %s, so the tier difference is zero by "
                       "construction and no contrast is computed", arm, target, upper_tier, lower_tier)
        return pd.Series(dtype=float)
    cells = _slice(scores, target=target, arm=arm, lead_day=level)
    by_community = unique_pivot(drop_degenerate_communities(cells, metric), "community_id", "tier", metric)
    if upper_tier not in by_community.columns or lower_tier not in by_community.columns:
        return pd.Series(dtype=float)
    paired = by_community[[upper_tier, lower_tier]].dropna()
    return (np.log(paired[upper_tier]) - np.log(paired[lower_tier])).rename("d")


def empty_contrast_reason(scores: pd.DataFrame, target: str, arm: str, level: str) -> str:
    """Why a tier contrast has no communities. The three causes are not the same statement.

    "Weather-free arm" is a claim about the arm. It must not be emitted for an arm that does not run on
    the target, or for one whose analysis cells all failed.
    """
    if tier_contrast_is_aliased(scores, target, arm, level):
        return "aliased forecast-tier cell, weather-free arm"
    present = _slice(scores, target=target, arm=arm, lead_day=level)
    if present.empty:
        return f"the arm does not run on {target} at level {level}"
    tiers = sorted(present.tier.unique())
    if not {ANALYSIS_TIER, FORECAST_TIER} <= set(tiers):
        return f"only the {', '.join(tiers)} tier is present, so there is nothing to contrast"
    return "no community is scored in both tiers"


def weather_cost_table(scores: pd.DataFrame, block_ids, arms=None, targets=("consumption", "generation"),
                       levels=(LEVEL_24_72H, LEVEL_72H), control_arm: str = SCORING_CONTROL_ARM,
                       metric: str = "mase") -> pd.DataFrame:
    """What forecast weather costs against analysis weather, per arm, target and lead-day level.

    This is the forecast-weather estimate (analysis against forecast weather). `24-72h` is the headline:
    lead day 1 carries analysis weather in every tier by construction, so the `72h` level dilutes the effect by a
    third and is reported as a sensitivity.

    Args:
        scores: per-community scores with `community_id`, `target`, `arm`, `tier`, `lead_day` and the metric
            column, one row per (community, target, arm, tier, lead_day) (else `unique_pivot` raises).
        block_ids: weather block per community_id.
        levels: lead-day levels; `24-72h` = lead hours 24..71, `72h` = all 72 lead hours.
        control_arm: arm flagged `is_control` in the table.
        metric: `mase`, `mae` or `rmse`.

    Returns:
        One row per (target, arm, level) with the fields of `estimate`, or `not_applicable` and its `reason`.
    """
    arms = list(arms) if arms is not None else sorted(scores.arm.unique())
    rows = []
    for target in targets:
        for arm in arms:
            for level in levels:
                d = _tier_log_difference(scores, target, arm, level, metric=metric)
                if len(d) == 0:
                    rows.append(dict(target=target, arm=arm, lead_day=level, n_communities=0,
                                     not_applicable=True,
                                     reason=empty_contrast_reason(scores, target, arm, level)))
                    continue
                rows.append(dict(target=target, arm=arm, lead_day=level, not_applicable=False,
                                 reason=None, is_control=arm == control_arm, **estimate(d, block_ids)))
    return pd.DataFrame(rows)


def lead_day_pairs(lead_days=("1", "2", "3")) -> list[tuple[str, str]]:
    """(later, earlier) lead-day pairs of the profile: every later day against the first, then each day against
    the one before it when that is not the first (1-2-3: 2 vs 1, 3 vs 1, 3 vs 2, i.e. tomorrow against today)"""
    days = [str(day) for day in lead_days]
    against_first = [(later, days[0]) for later in days[1:]]
    stepwise = [(later, earlier) for earlier, later in zip(days[1:], days[2:])]
    return against_first + stepwise


def lead_day_profile(scores: pd.DataFrame, block_ids, arm: str, tier: str,
                     targets=("consumption", "generation"), lead_days=("1", "2", "3"),
                     metric: str = "mase") -> pd.DataFrame:
    """How the error grows with forecast age, one arm, one tier: the pairs of `lead_day_pairs`"""
    check_metric(metric)
    rows = []
    for target in targets:
        cells = _slice(scores, target=target, arm=arm, tier=tier)
        by_community = unique_pivot(drop_degenerate_communities(cells, metric), "community_id", "lead_day", metric)
        for later, base in lead_day_pairs(lead_days):
            if later not in by_community.columns or base not in by_community.columns:
                continue
            paired = by_community[[later, base]].dropna()
            d = (np.log(paired[later]) - np.log(paired[base])).rename("d")
            rows.append(dict(target=target, arm=arm, tier=tier, contrast=f"lead day {later} vs {base}",
                             **estimate(d, block_ids)))
    return pd.DataFrame(rows)


def roster_table(scores: pd.DataFrame, block_ids, control_arm: str = SCORING_CONTROL_ARM,
                 targets=("consumption", "generation"), level: str = LEVEL_24_72H,
                 tier: str = FORECAST_TIER, metric: str = "mase") -> pd.DataFrame:
    """Every arm against the control, on the main tier and level.

    Descriptive. A ratio below 1 means the arm beats the control; `share_same_sign` says in how
    many of the communities it does. `RELEVANCE_MARGIN` only sets the `within_relevance_margin`
    flag; it is a reporting convention, not a decision rule.

    Args:
        scores: per-community scores as for `weather_cost_table`.
        block_ids: weather block per community_id.
        level: lead-day level; the default `24-72h` = lead hours 24..71.
        tier: weather tier, `analysis` or `aifs`.
        metric: `mase`, `mae` or `rmse`.

    Returns:
        One row per (target, arm) other than the control with the fields of `estimate`, `beats_control` and
        `within_relevance_margin`, sorted by target and ratio.
    """
    rows = []
    for target in targets:
        cells = _slice(scores, target=target, tier=tier, lead_day=level)
        for arm in sorted(cells.arm.unique()):
            if arm == control_arm:
                continue
            d = paired_log_differences(cells, arm, control_arm, metric)
            if len(d) == 0:
                continue
            row = dict(target=target, arm=arm, tier=tier, lead_day=level, **estimate(d, block_ids))
            row["beats_control"] = row["ratio"] < 1.0
            row["within_relevance_margin"] = abs(row["mean_log_ratio"]) < math.log(1 + RELEVANCE_MARGIN)
            rows.append(row)
    if not rows:
        LOGGER.warning("roster table empty: no arm pairs with the control at tier %s, level %s", tier, level)
        return pd.DataFrame(columns=["target", "arm", "tier", "lead_day", "ratio"])
    return pd.DataFrame(rows).sort_values(["target", "ratio"]).reset_index(drop=True)


def unique_pivot(scores: pd.DataFrame, index: str, columns: str, values: str = "mase") -> pd.DataFrame:
    """`pivot` that names the offenders when a (index, columns) cell is not unique.

    A silent `aggfunc="first"` here is how a second training window or normalisation level enters a
    paired contrast unnoticed and decides the result by row order.
    """
    counts = scores.groupby([index, columns], observed=True).size()
    duplicated = counts[counts > 1]
    if len(duplicated):
        raise ValueError(f"{len(duplicated)} ({index}, {columns}) cells hold more than one score, so the "
                         f"contrast is not defined; restrict the factors first "
                         f"(offenders: {duplicated.head(5).to_dict()})")
    return scores.pivot(index=index, columns=columns, values=values)

def paired_log_differences(scores: pd.DataFrame, arm: str, ref_arm: str, metric: str = "mase") -> pd.Series:
    """log metric_arm,c - log metric_ref,c on the communities scored for both, indexed by community_id"""
    check_metric(metric)
    by_community = unique_pivot(drop_degenerate_communities(scores, metric), "community_id", "arm", metric)
    if arm not in by_community.columns or ref_arm not in by_community.columns:
        return pd.Series(dtype=float)
    paired = by_community[[arm, ref_arm]].dropna()
    return (np.log(paired[arm]) - np.log(paired[ref_arm])).rename("d")

def _slice(scores: pd.DataFrame, **conditions) -> pd.DataFrame:
    mask = np.ones(len(scores), dtype=bool)
    for column, value in conditions.items():
        mask &= (scores[column] == value).to_numpy()
    return scores[mask]

def tier_contrast_is_aliased(scores: pd.DataFrame, target: str, arm: str, level: str,
                             upper_tier: str = FORECAST_TIER, lower_tier: str = ANALYSIS_TIER) -> bool:
    """True when one side of the tier contrast is an alias of the other.

    A weather-free arm runs in the analysis tier only and its forecast-tier cell is the same predictions
    under another label, so its tier difference is zero by construction. That is not evidence about
    weather and must be reported as not applicable, never as a measured zero.
    """
    if ALIAS_COLUMN not in scores.columns:
        return False
    cells = _slice(scores, target=target, arm=arm, lead_day=level)
    cells = cells[cells.tier.isin([upper_tier, lower_tier])]
    return bool(cells[ALIAS_COLUMN].fillna(False).astype(bool).any())


