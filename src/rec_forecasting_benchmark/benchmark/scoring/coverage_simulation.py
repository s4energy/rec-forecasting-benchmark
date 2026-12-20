"""Coverage simulation of the interval methods of `intervals.py`, calibrated to the benchmark's variance structure.

The model is a log-ratio panel over communities c (in weather blocks), calendar weeks w and the two
sides a and b of a contrast:

    SAE_b,cw = H exp(a_w)
    SAE_a,cw = SAE_b,cw exp(mu + b_block(c) + u_c + v_w + e_cw)

with a_w ~ N(0, sd_baseline_week^2) iid, b ~ N(0, sd_block^2), u ~ N(0, sd_community^2),
e ~ N(0, sd_residual^2) iid and v an AR(1) process on the calendar of stationary sd `sd_week` and lag-1
correlation `phi`. The components are estimated from the week log ratios of one benchmark contrast
(`week_log_ratios`, `estimate_components`), then data sets of the same shape are drawn from the model
(`simulate_sides`) and every interval method is run on each (`coverage_run`).

Target of the interval: `true_value`. The statistic is the mean over communities of
log(sum_w SAE_a,cw / sum_w SAE_b,cw), a ratio of sums over weeks, so it targets the mean of b + u (zero)
plus mu plus log E[exp(v + e)], not mu itself.

Units: SAE in kWh summed over H = 168 hours per lead day (the scale cancels in every log ratio); the components,
`true_value` and the statistics are on the natural-log scale of an MAE ratio; weeks are calendar positions.

Family bands (`band_coverage_run`) simulate several readings at once under one of two between-reading schemes,
both modelling conventions: `EXCHANGEABLE_SCHEME`, the random effects of readings of one target correlated
with rho in [0, 1] (`simulate_correlated_sides`); `IDENTITY_SCHEME` for a target whose three readings satisfy
log(a/c) = log(a/b) + log(b/c) (a stage ladder), two base readings with effects correlated with rho in [-1, 1]
(`simulate_identity_sides`) and the third formed as their sum.
"""

import dataclasses
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import intervals

LOGGER = logging.getLogger("benchmark.scoring.coverage_simulation")

SIMULATED_DAY_COUNT = 3
SIMULATED_LEVEL_DAYS = [1, 2]
CONFIDENCE_LEVEL = 0.95
MAX_ABS_PHI = 0.99
ALTERNATING_PASSES = 200
ALTERNATING_TOLERANCE = 1e-12
DEFAULT_METHODS = intervals.ALL_METHODS


@dataclass
class VarianceComponents:
    """Estimated (or chosen) components of the model in the module docstring.

    `sd_*` are the floored estimates the simulation uses. The `*_unfloored` fields are the variance
    estimates before flooring at zero (negative means the moment estimate is below its own noise).
    """
    mu: float
    sd_block: float
    sd_community: float
    sd_week: float
    phi: float
    sd_residual: float
    sd_baseline_week: float
    n_communities: int
    n_weeks: int
    variance_block_unfloored: float = float("nan")
    variance_community_unfloored: float = float("nan")
    variance_week_unfloored: float = float("nan")
    lag_one_autocovariance: float = float("nan")


def week_log_ratios(week_sums: intervals.WeekSums, communities, cell_a: tuple[str, str], cell_b: tuple[str, str],
                    days: list[int]) -> pd.DataFrame:
    """y = log(SAE_a / SAE_b) per (community, calendar week) over the level's `days` (zero-based).

    Columns: community_id, week_position, y, hours (of side b), log_sae_b (carried for the baseline week variance).
    Seeds are averaged. A (community, week) without hours or with a zero error sum on either side has no
    finite ratio and is left out.
    """
    communities = list(communities)
    error_a, hours_a = week_sums.side(communities, cell_a, "mase")
    error_b, hours_b = week_sums.side(communities, cell_b, "mase")
    sum_a = error_a[..., days].sum(axis=-1).mean(axis=1)
    sum_b = error_b[..., days].sum(axis=-1).mean(axis=1)
    hours = hours_b[..., days].sum(axis=-1).mean(axis=1)
    usable = (hours_a[..., days].sum(axis=-1).mean(axis=1) > 0) & (hours > 0) & (sum_a > 0) & (sum_b > 0)
    community_index, week_index = np.nonzero(usable)
    return pd.DataFrame(dict(
        community_id=np.asarray(communities)[community_index], week_position=week_sums.week_positions[week_index],
        y=np.log(sum_a[community_index, week_index]) - np.log(sum_b[community_index, week_index]),
        hours=hours[community_index, week_index], log_sae_b=np.log(sum_b[community_index, week_index])))


def two_way_demeaned(y: np.ndarray, row: np.ndarray, column: np.ndarray) -> np.ndarray:
    """Residual of y after removing row and column means, by alternating projections (unbalanced panels)"""
    residual = y.astype(float).copy()
    n_rows, n_columns = int(row.max()) + 1, int(column.max()) + 1
    for _ in range(ALTERNATING_PASSES):
        before = residual.copy()
        residual -= (np.bincount(row, weights=residual, minlength=n_rows) / np.bincount(row, minlength=n_rows))[row]
        residual -= (np.bincount(column, weights=residual, minlength=n_columns)
                     / np.bincount(column, minlength=n_columns))[column]
        if np.max(np.abs(residual - before)) < ALTERNATING_TOLERANCE:
            break
    return residual


def estimate_components(log_ratios: pd.DataFrame, block_ids) -> VarianceComponents:
    """Method-of-moments components from the week log ratios of one contrast.

    - residual variance: sum of squares of the two-way demeaned y over N - C - W + 1 degrees of freedom;
    - week variance: variance of the week means minus the mean of sigma_e^2 / (communities in the week),
      floored at 0; phi: lag-1 autocovariance of the week means over consecutive calendar positions
      divided by that variance (clipped to +-0.99, 0 when the variance is 0);
    - community and block variances: one-way ANOVA of the community means by weather block, the
      within-block mean square less the mean of sigma_e^2 / (weeks of the community) for the community
      part and (MSB - MSW) / n0 for the block part, both floored at 0;
    - baseline week variance: variance over weeks of the mean over communities of the community-demeaned
      log SAE_b.
    """
    frame = log_ratios[np.isfinite(log_ratios.y)]
    community_ids, community_index = np.unique(frame.community_id.to_numpy(), return_inverse=True)
    positions, week_index = np.unique(frame.week_position.to_numpy(), return_inverse=True)
    n_obs, n_communities, n_weeks = len(frame), len(community_ids), len(positions)
    y = frame.y.to_numpy(dtype=float)
    weeks_per_community = np.bincount(community_index, minlength=n_communities).astype(float)
    communities_per_week = np.bincount(week_index, minlength=n_weeks).astype(float)

    community_means = np.bincount(community_index, weights=y, minlength=n_communities) / weeks_per_community
    mu = float(community_means.mean())
    degrees = max(n_obs - n_communities - n_weeks + 1, 1)
    residual = two_way_demeaned(y, community_index, week_index)
    variance_residual = float(np.sum(residual ** 2) / degrees)

    week_means = np.bincount(week_index, weights=y, minlength=n_weeks) / communities_per_week
    noise = variance_residual * float(np.mean(1.0 / communities_per_week))
    variance_week = float(np.var(week_means, ddof=1)) - noise if n_weeks > 1 else float("nan")
    centred = week_means - week_means.mean()
    consecutive = np.flatnonzero(np.diff(positions) == 1)
    lag_one = float(np.mean(centred[consecutive] * centred[consecutive + 1])) if len(consecutive) else float("nan")
    if np.isfinite(variance_week) and variance_week > 0 and np.isfinite(lag_one):
        phi = float(np.clip(lag_one / variance_week, -MAX_ABS_PHI, MAX_ABS_PHI))
    else:
        phi = 0.0

    block_of_community = pd.Series(block_ids).reindex(community_ids)
    if block_of_community.isna().any():
        raise KeyError(f"no block id for communities {list(community_ids[block_of_community.isna().to_numpy()])}")
    _, block_index = np.unique(block_of_community.to_numpy(), return_inverse=True)
    n_blocks = int(block_index.max()) + 1
    block_sizes = np.bincount(block_index, minlength=n_blocks).astype(float)
    block_means = np.bincount(block_index, weights=community_means, minlength=n_blocks) / block_sizes
    within = float(np.sum((community_means - block_means[block_index]) ** 2))
    within_df = n_communities - n_blocks
    mean_square_within = within / within_df if within_df > 0 else float("nan")
    community_noise = variance_residual * float(np.mean(1.0 / weeks_per_community))
    if np.isfinite(mean_square_within):
        variance_community = mean_square_within - community_noise
    else:
        variance_community = float("nan")
    if n_blocks > 1 and np.isfinite(mean_square_within):
        mean_square_between = float(np.sum(block_sizes * (block_means - community_means.mean()) ** 2)
                                    / (n_blocks - 1))
        n_zero = (n_communities - float(np.sum(block_sizes ** 2)) / n_communities) / (n_blocks - 1)
        variance_block = (mean_square_between - mean_square_within) / n_zero
    else:
        variance_block = float("nan")

    log_b = frame.log_sae_b.to_numpy(dtype=float)
    log_b = log_b - (np.bincount(community_index, weights=log_b,
                                 minlength=n_communities) / weeks_per_community)[community_index]
    baseline_means = np.bincount(week_index, weights=log_b, minlength=n_weeks) / communities_per_week
    variance_baseline = float(np.var(baseline_means, ddof=1)) if n_weeks > 1 else 0.0

    def root(value: float) -> float:
        return float(np.sqrt(value)) if np.isfinite(value) and value > 0 else 0.0

    return VarianceComponents(
        mu=mu, sd_block=root(variance_block), sd_community=root(variance_community), sd_week=root(variance_week),
        phi=phi, sd_residual=root(variance_residual), sd_baseline_week=root(variance_baseline),
        n_communities=n_communities, n_weeks=n_weeks, variance_block_unfloored=float(variance_block),
        variance_community_unfloored=float(variance_community), variance_week_unfloored=float(variance_week),
        lag_one_autocovariance=lag_one)


def ar1_series(length: int, sd: float, phi: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1) of marginal sd `sd` and lag-1 correlation `phi`, started from its stationary law"""
    innovations = rng.standard_normal(length)
    series = np.empty(length)
    series[0] = sd * innovations[0]
    scale = sd * np.sqrt(1.0 - phi ** 2)
    for step in range(1, length):
        series[step] = phi * series[step - 1] + scale * innovations[step]
    return series


def simulate_sides(components: VarianceComponents, block_index, week_positions, rng: np.random.Generator,
                   hours: float = 168.0) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Draw `(side_a, side_b)` as `intervals` takes them: `(error_sum, n_hours)`, each (C, 1, W, 3).

    The level's days (`SIMULATED_LEVEL_DAYS`, lead days 2 and 3) carry the same error sum and `hours` each,
    day 1 is empty. `week_positions` are the calendar positions of the W weeks present; the AR(1) runs on the
    whole calendar span and is read off at them, so gaps in the calendar are kept.
    """
    block_index = np.asarray(block_index, dtype=int)
    positions = np.asarray(week_positions, dtype=int)
    n_blocks = int(block_index.max()) + 1
    block_effect = rng.normal(0.0, components.sd_block, size=n_blocks)[block_index]
    community_effect = rng.normal(0.0, components.sd_community, size=len(block_index))
    baseline = rng.normal(0.0, components.sd_baseline_week, size=len(positions))
    week_effect = ar1_series(int(positions.max()) + 1, components.sd_week, components.phi, rng)[positions]
    noise = rng.normal(0.0, components.sd_residual, size=(len(block_index), len(positions)))
    error_b = hours * np.exp(baseline)[None, :] * np.ones((len(block_index), 1))
    error_a = error_b * np.exp(components.mu + (block_effect + community_effect)[:, None]
                               + week_effect[None, :] + noise)

    def as_side(error: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sums = np.zeros((error.shape[0], 1, error.shape[1], SIMULATED_DAY_COUNT))
        counts = np.zeros_like(sums)
        for day in SIMULATED_LEVEL_DAYS:
            sums[:, 0, :, day] = error
            counts[:, 0, :, day] = hours
        return sums, counts

    return as_side(error_a), as_side(error_b)


def true_value(components: VarianceComponents) -> float:
    """mu + (sd_week^2 + sd_residual^2) / 2, the limit of the statistic over many weeks.

    Per community the statistic is log(sum_w H e^{a_w} e^{mu + b + u + v_w + e_cw}) - log(sum_w H e^{a_w}).
    For many weeks the sums behave like W times their expectations; a, v and e are independent, so the
    ratio tends to e^{mu + b + u} E[e^{v}] E[e^{e}] = e^{mu + b + u + (sd_week^2 + sd_residual^2) / 2}.
    The community effects b + u have mean zero over the population, which gives the formula. The
    estimator is a ratio of sums, not a mean of log ratios, so this differs from mu by the second-order term.
    """
    return float(components.mu + (components.sd_week ** 2 + components.sd_residual ** 2) / 2.0)


def community_log_ratios(side_a, side_b, days: list[int]) -> np.ndarray:
    """Per-community log MAE_a - log MAE_b at full weight (mean over the level's days and seeds)"""
    def log_mae(side) -> np.ndarray:
        error_sum, hours = side
        return np.log((error_sum[..., days].sum(axis=2) / hours[..., days].sum(axis=2)).mean(axis=-1)
                      .mean(axis=1))
    return log_mae(side_a) - log_mae(side_b)


def interval_for_method(method: str, side_a, side_b, d: np.ndarray, block_index, week_positions,
                        days: list[int], n_resamples: int, seed: int) -> tuple[float, float]:
    """Log-scale limits of one interval method (`intervals.ALL_METHODS`) on one simulated replication"""
    if method == "block_percentile":
        return intervals.block_percentile_interval_log(d, block_index, seed)
    if method == "t":
        return intervals.t_interval_log(d)
    if method == "bca":
        return intervals.bca_interval_log(d, block_index, n_resamples, seed)
    if method in ("two_way", *intervals.ROBUSTNESS_METHODS):
        week_scheme, block_length = intervals.method_week_scheme(method)
        result = intervals.two_way_interval_log(side_a, side_b, block_index, days, days, n_resamples, seed,
                                                week_scheme=week_scheme, block_length=block_length,
                                                week_positions=week_positions)
        return result["ci_low"], result["ci_high"]
    raise ValueError(f"unknown interval method {method!r}; choose from {list(intervals.ALL_METHODS)}")


def coverage_run(components: VarianceComponents, block_index, week_positions, methods, n_reps: int,
                 n_resamples: int, seed: int) -> pd.DataFrame:
    """Share of replications whose 95 % interval contains `true_value`, per method.

    Replication r draws its data from the r-th child of `SeedSequence(seed)`; the interval seed is another
    word of the same child, so the result is a function of the arguments only. An undefined interval (NaN)
    counts in `n_undefined` and not in the coverage. `median_width_ratio_to_two_way` is the median over
    replications of the log-scale width relative to the `two_way` width of the same data (NaN when
    `two_way` is not among the methods).
    """
    methods = list(methods)
    block_index = np.asarray(block_index, dtype=int)
    week_positions = np.asarray(week_positions, dtype=int)
    truth = true_value(components)
    covered = {method: [] for method in methods}
    widths = {method: [] for method in methods}
    for child in np.random.SeedSequence(seed).spawn(n_reps):
        rng = np.random.default_rng(child)
        interval_seed = int(child.generate_state(1)[0])
        side_a, side_b = simulate_sides(components, block_index, week_positions, rng)
        d = community_log_ratios(side_a, side_b, SIMULATED_LEVEL_DAYS)
        for method in methods:
            low, high = interval_for_method(method, side_a, side_b, d, block_index, week_positions,
                                            SIMULATED_LEVEL_DAYS, n_resamples, interval_seed)
            defined = bool(np.isfinite(low) and np.isfinite(high))
            covered[method].append(float(low <= truth <= high) if defined else np.nan)
            widths[method].append(high - low if defined else np.nan)
    rows = []
    for method in methods:
        hits = np.asarray(covered[method], dtype=float)
        defined = np.isfinite(hits)
        coverage = float(hits[defined].mean()) if defined.any() else np.nan
        reference = np.asarray(widths.get("two_way", [np.nan] * n_reps), dtype=float)
        ratio = np.asarray(widths[method], dtype=float) / reference
        rows.append(dict(
            method=method, coverage=coverage,
            mc_se=float(np.sqrt(coverage * (1.0 - coverage) / defined.sum())) if defined.any() else np.nan,
            mean_log_width=float(np.nanmean(widths[method])) if defined.any() else np.nan,
            median_width_ratio_to_two_way=float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else np.nan,
            n_reps=n_reps, n_undefined=int((~defined).sum())))
    return pd.DataFrame(rows)


def with_phi(components: VarianceComponents, phi: float) -> VarianceComponents:
    """A copy of `components` with `phi` replaced"""
    return dataclasses.replace(components, phi=float(phi))


@dataclass
class TargetDesign:
    """Shape of one target's data in a family-band simulation: components, the weather-block key of every
    community, and the ISO week labels with their calendar positions (counted from the target's first week)"""
    components: VarianceComponents
    block_keys: np.ndarray
    week_labels: np.ndarray
    week_positions: np.ndarray


EXCHANGEABLE_SCHEME = "exchangeable_effects"
IDENTITY_SCHEME = "ladder_identity"


def correlated_effect(shared: np.ndarray, own: np.ndarray, rho: float) -> np.ndarray:
    """sqrt(rho) * shared + sqrt(1 - rho) * own: same law as each part when both have it, correlation rho"""
    return np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * own


def simulate_correlated_sides(components: VarianceComponents, block_index, week_positions, n_readings: int,
                              rho: float, rng: np.random.Generator, hours: float = 168.0) -> list[tuple]:
    """`n_readings` draws of `(side_a, side_b)` of `simulate_sides`, each with the marginal law of that function.

    Between readings the block effect b, the community effect u, the AR(1) week effect v and the baseline week
    effect a share a common part: each is sqrt(rho) * shared + sqrt(1 - rho) * own, so two readings have
    correlation rho in each of them; the residual e is independent per reading. rho = 0 gives independent
    readings. The shared parts are drawn first, then the own parts reading by reading.
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must lie in [0, 1], got {rho}")
    block_index = np.asarray(block_index, dtype=int)
    positions = np.asarray(week_positions, dtype=int)
    n_blocks, n_communities, n_weeks = int(block_index.max()) + 1, len(block_index), len(positions)
    calendar_length = int(positions.max()) + 1

    def effects() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        block = rng.normal(0.0, components.sd_block, size=n_blocks)[block_index]
        community = rng.normal(0.0, components.sd_community, size=n_communities)
        baseline = rng.normal(0.0, components.sd_baseline_week, size=n_weeks)
        week = ar1_series(calendar_length, components.sd_week, components.phi, rng)[positions]
        return block, community, baseline, week

    shared = effects()
    readings = []
    for _ in range(n_readings):
        block, community, baseline, week = (correlated_effect(common, own, rho)
                                            for common, own in zip(shared, effects()))
        noise = rng.normal(0.0, components.sd_residual, size=(n_communities, n_weeks))
        error_b = hours * np.exp(baseline)[None, :] * np.ones((n_communities, 1))
        error_a = error_b * np.exp(components.mu + (block + community)[:, None] + week[None, :] + noise)
        readings.append((_as_simulated_side(error_a, hours), _as_simulated_side(error_b, hours)))
    return readings


def standardised_mix(first: np.ndarray, second: np.ndarray, rho: float) -> np.ndarray:
    """rho * first + sqrt(1 - rho^2) * second for independent standardised parts: standardised again, correlation
    rho with `first`, valid for rho in [-1, 1]"""
    return rho * first + np.sqrt(1.0 - rho ** 2) * second


def simulate_identity_sides(components: VarianceComponents, block_index, week_positions, rho: float,
                            rng: np.random.Generator, hours: float = 168.0) -> list[tuple]:
    """Two base readings `[(side_a, side_b), (side_a, side_b)]`, each with the marginal law of `simulate_sides`.

    The weather-block, community, baseline week and AR(1) week effects are drawn standardised (sd 1, the AR(1)
    with the components' phi); reading 1 takes the first draw z1, reading 2 takes rho * z1 + sqrt(1 - rho^2) * z2
    (`standardised_mix`), each scaled by the component's sd, so the correlation of each effect between the two
    readings is rho in [-1, 1] and each marginal law is unchanged (a mix of two independent stationary AR(1) with
    one phi is that AR(1)). The residuals are independent per reading, as in `simulate_correlated_sides`."""
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must lie in [-1, 1], got {rho}")
    block_index = np.asarray(block_index, dtype=int)
    positions = np.asarray(week_positions, dtype=int)
    n_blocks, n_communities, n_weeks = int(block_index.max()) + 1, len(block_index), len(positions)
    calendar_length = int(positions.max()) + 1

    def standardised() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (rng.standard_normal(n_blocks)[block_index], rng.standard_normal(n_communities),
                rng.standard_normal(n_weeks), ar1_series(calendar_length, 1.0, components.phi, rng)[positions])

    first = standardised()
    second = tuple(standardised_mix(one, two, rho) for one, two in zip(first, standardised()))
    readings = []
    for block, community, baseline, week in (first, second):
        noise = rng.normal(0.0, components.sd_residual, size=(n_communities, n_weeks))
        error_b = hours * np.exp(components.sd_baseline_week * baseline)[None, :] * np.ones((n_communities, 1))
        error_a = error_b * np.exp(components.mu + (components.sd_block * block + components.sd_community
                                                    * community)[:, None] + components.sd_week * week[None, :] + noise)
        readings.append((_as_simulated_side(error_a, hours), _as_simulated_side(error_b, hours)))
    return readings


def _as_simulated_side(error: np.ndarray, hours: float) -> tuple[np.ndarray, np.ndarray]:
    sums = np.zeros((error.shape[0], 1, error.shape[1], SIMULATED_DAY_COUNT))
    counts = np.zeros_like(sums)
    for day in SIMULATED_LEVEL_DAYS:
        sums[:, 0, :, day] = error
        counts[:, 0, :, day] = hours
    return sums, counts


def band_replication(designs: dict[str, TargetDesign], reading_targets: list[str], rho: float,
                     n_resamples: int, rng: np.random.Generator, draw_seed: int,
                     identities: dict[str, tuple[int, int, int]] | None = None) -> dict:
    """One replication of a family band: simulated readings, one joint iid draw, the sup-t band.

    Readings of a target without an identity come from `simulate_correlated_sides` (effect correlation rho in
    [0, 1]); a target in `identities` = {target: (first, second, total)} (reading positions with
    log total = log first + log second) has its two base readings from `simulate_identity_sides` (effect
    correlation rho in [-1, 1]) and the total reading as their sum: its estimate and every draw are the sums of the
    base readings' (exact on the log scale, as each per-community statistic of the total is), its truth the sum of
    their truths. Targets are independent and simulated in the order of their first reading. The draw is
    `intervals.joint_draw_counts` over the union of the weather-block keys and ISO week labels of all readings; each
    reading takes its columns with `intervals.union_columns` and its statistic from `intervals.two_way_statistic`;
    the band is `intervals.sup_t_band_detailed` (quantile method "higher"), as
    `family_evaluation.evaluate_outcomes` does. Returns estimates and truths (log MAE ratios), the band, the draws,
    and per reading the percentile interval of its draws (`two_way` level) and its single-reading studentised
    interval (sup-t over that reading alone).
    """
    reading_targets = list(reading_targets)
    identities = identities or {}
    order = list(dict.fromkeys(reading_targets))
    sides = {}
    for target in order:
        design = designs[target]
        block_index = np.unique(design.block_keys, return_inverse=True)[1]
        positions = [position for position, name in enumerate(reading_targets) if name == target]
        if target in identities:
            first, second, total = identities[target]
            if sorted((first, second, total)) != positions:
                raise ValueError(f"identity {identities[target]} of {target} does not name its readings {positions}")
            base = simulate_identity_sides(design.components, block_index, design.week_positions, rho, rng)
            sides.update({first: base[0], second: base[1]})
        else:
            sides.update(zip(positions, simulate_correlated_sides(design.components, block_index,
                                                                  design.week_positions, len(positions), rho, rng)))
    block_union = np.unique(np.concatenate([designs[target].block_keys for target in order]))
    week_union = np.unique(np.concatenate([designs[target].week_labels for target in order]))
    block_counts, week_counts = intervals.joint_draw_counts(block_union, week_union, n_resamples, draw_seed)
    estimates = np.full(len(reading_targets), np.nan)
    draws = np.full((len(reading_targets), n_resamples), np.nan)
    for position, target in enumerate(reading_targets):
        if position not in sides:
            continue
        design = designs[target]
        side_a, side_b = sides[position]
        estimates[position] = float(community_log_ratios(side_a, side_b, SIMULATED_LEVEL_DAYS).mean())
        draws[position], _ = intervals.two_way_statistic(
            side_a, side_b, intervals.union_columns(block_union, design.block_keys), SIMULATED_LEVEL_DAYS,
            SIMULATED_LEVEL_DAYS, block_counts, week_counts[:, intervals.union_columns(week_union, design.week_labels)])
    truths = np.array([true_value(designs[target].components) for target in reading_targets])
    for first, second, total in identities.values():
        estimates[total] = estimates[first] + estimates[second]
        draws[total] = draws[first] + draws[second]
        truths[total] = truths[first] + truths[second]
    band = intervals.sup_t_band_detailed(estimates, draws)
    tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
    percentile = np.full((len(reading_targets), 2), np.nan)
    studentised = np.full((len(reading_targets), 2), np.nan)
    for position in range(len(reading_targets)):
        finite = draws[position][np.isfinite(draws[position])]
        if len(finite):
            percentile[position] = np.quantile(finite, [tail, 1.0 - tail])
        single = intervals.sup_t_band_detailed(estimates[position:position + 1], draws[position:position + 1])
        studentised[position] = single.lower[0], single.upper[0]
    return dict(estimates=estimates, truths=truths, band=band, draws=draws, percentile=percentile,
                studentised=studentised)


def same_target_reading_correlations(estimates: np.ndarray, reading_targets: list[str]) -> np.ndarray:
    """Pearson correlation over replications of the estimates of every pair of readings of one target
    (`estimates` replications x readings, rows with a non-finite value left out); empty without such a pair"""
    finite = estimates[np.isfinite(estimates).all(axis=1)]
    values = []
    for first in range(len(reading_targets)):
        for second in range(first + 1, len(reading_targets)):
            if reading_targets[first] != reading_targets[second] or len(finite) < 3:
                continue
            pair = finite[:, [first, second]]
            if pair.std(axis=0).min() > 0:
                values.append(float(np.corrcoef(pair.T)[0, 1]))
    return np.asarray(values, dtype=float)


def band_coverage_run(designs: dict[str, TargetDesign], reading_targets: list[str], rho: float, n_reps: int,
                      n_resamples: int, seed: int,
                      identities: dict[str, tuple[int, int, int]] | None = None) -> tuple[dict, pd.DataFrame]:
    """Simulated simultaneous coverage of a family's sup-t band, and per reading its band and pointwise coverage.

    Replication r draws its data from the r-th child of `SeedSequence(seed)` and its joint bootstrap draw from
    another word of the same child (as `coverage_run`). A replication counts as covered when the band uses every
    reading and contains every reading's `true_value`; a replication in which the band leaves a reading out
    counts in `n_undefined` and not in the coverage, so `n_reps` of the result is the number of defined
    replications and `mcse` = sqrt(c (1 - c) / n_reps). Per reading: `band_coverage` (defined replications of the
    band), `pointwise_two_way_coverage` (the 95 % percentile interval of its own draws, the `two_way` interval of
    the family's estimates), `pointwise_studentised_coverage` (sup-t over that reading alone on the same draws,
    nested in the band by construction). `identities` as in `band_replication`. The summary also carries the
    measured correlation over replications of the estimates of readings of one target
    (`reading_correlation_mean/min/max`, NaN without such a pair), which is not rho: rho correlates the random
    effects, the readings also differ by their residuals.
    """
    reading_targets = list(reading_targets)
    n_readings = len(reading_targets)
    simultaneous, critical = [], []
    band_hits = np.full((n_reps, n_readings), np.nan)
    percentile_hits = np.full((n_reps, n_readings), np.nan)
    studentised_hits = np.full((n_reps, n_readings), np.nan)
    estimates = np.full((n_reps, n_readings), np.nan)
    for replication, child in enumerate(np.random.SeedSequence(seed).spawn(n_reps)):
        rng = np.random.default_rng(child)
        draw_seed = int(child.generate_state(1)[0])
        result = band_replication(designs, reading_targets, rho, n_resamples, rng, draw_seed, identities)
        estimates[replication] = result["estimates"]
        band, truths = result["band"], result["truths"]
        inside = (band.lower <= truths) & (truths <= band.upper)
        band_hits[replication] = np.where(band.used, inside, np.nan)
        simultaneous.append(float(inside.all()) if band.used.all() else np.nan)
        critical.append(band.critical)
        for hits, limits in ((percentile_hits, result["percentile"]), (studentised_hits, result["studentised"])):
            defined = np.isfinite(limits).all(axis=1)
            hits[replication] = np.where(defined, (limits[:, 0] <= truths) & (truths <= limits[:, 1]), np.nan)
    simultaneous = np.asarray(simultaneous, dtype=float)
    defined = np.isfinite(simultaneous)
    coverage = float(simultaneous[defined].mean()) if defined.any() else np.nan
    n_defined = int(defined.sum())
    summary = dict(coverage=coverage,
                   mcse=float(np.sqrt(coverage * (1.0 - coverage) / n_defined)) if n_defined else np.nan,
                   n_reps=n_defined, n_reps_run=n_reps, n_undefined=int(n_reps - n_defined),
                   n_readings=n_readings, mean_critical=float(np.nanmean(critical)) if n_reps else np.nan)
    correlations = same_target_reading_correlations(estimates, reading_targets)
    summary.update(reading_correlation_mean=float(correlations.mean()) if len(correlations) else np.nan,
                   reading_correlation_min=float(correlations.min()) if len(correlations) else np.nan,
                   reading_correlation_max=float(correlations.max()) if len(correlations) else np.nan)

    def share(hits: np.ndarray, column: int) -> float:
        values = hits[:, column]
        return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan

    truths = [true_value(designs[target].components) for target in reading_targets]
    for first, second, total in (identities or {}).values():
        truths[total] = truths[first] + truths[second]
    readings = pd.DataFrame([dict(
        reading=column, target=target, true_value=truths[column],
        band_coverage=share(band_hits, column), pointwise_two_way_coverage=share(percentile_hits, column),
        pointwise_studentised_coverage=share(studentised_hits, column),
        n_band_undefined=int(np.isnan(band_hits[:, column]).sum())) for column, target in enumerate(reading_targets)])
    return summary, readings
