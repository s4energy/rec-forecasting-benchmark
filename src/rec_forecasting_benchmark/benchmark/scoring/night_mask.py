"""Night-hour daylight-mask measurement of generation contrasts.

Primary generation contrasts are scored over all hours. One measurement checks whether
dropping the night hours moves any conclusion. Per declared contrast of a families YAML, on the same communities
and the same origins:

- the all-hours ratio and the masked ratio (geometric mean over communities of MAE_a / MAE_b), both with the
  two-way 95 % interval;
- the shift = log(masked ratio / all-hours ratio) = mean over communities of (d_masked - d_all), with the
  90 % two-way interval of the *same* bootstrap draws (`intervals.draw_counts` once, `intervals.two_way_statistic`
  for both views, the difference taken per draw), read as a TOST against the margin
  +-`inference.RELEVANCE_MARGIN`: `unchanged` = the interval lies inside [1/(1+m), 1+m], `shifted` = it
  lies entirely beyond one limit, `undecided` otherwise. A sup-t band over the readings of one stratum, level
  and metric is carried beside it (`verdict_sup_t`, descriptive);
- sign flips (the ratio changes side of 1) beside it, and rank flips of the family's labels (geometric mean MAE).

Binding conventions:

- the mask is the solar zenith at the hour centre (stored UTC stamp + 30 min) below 85 degrees; coordinates come
  only from the sites table `sites.csv` of the data root;
- every reading is also split by the frozen sample label `admitted_communities.csv:generation_stratum`
  (`pv`, `mixed`); the unsplit `all` row is the sum of the two, not a substitute for them;
- the sample (communities, origins, failed removal, 5 % rule) is decided on all hours and only then cut to the
  daylight hours of those very origins, so the mask removes the same rows of every arm (a mask that dropped an
  origin of one view raises); the denominator table and the reportable floor come from the series, never from
  the mask;
- pooled R2 on the mask takes the SST mean over the **masked** hours (the pooled sufficient statistics of the
  kept rows, `scoring.metrics_from_sums`), not the all-hours mean: the convention moves masked R2 noticeably;
- climatology skill = 1 - geometric mean of MAE_arm / MAE_climatology_7d, both on the mask, on the sample of the
  family; only when a `climatology_7d` selector is declared and its cells exist. Absent cells give an explicit
  status and no table; nothing replaces them. The all-hours skill is printed beside it, labelled as such;
- lead hours 24-71 (level `24-72h`) are primary, lead day 1 (`1`) is read separately.

Generation clips predictions at 0 where `scoring.prepare_predictions` does (all generation cells). Only the
reading of the cells is hooked (`frame_filter` of `evaluation_io.read_indexed_statistics` and
`family_evaluation.read_family_statistics`); scoring, samples and intervals are the repo's.
"""

import dataclasses
import logging
import math
import pathlib

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run import data_loading
from rec_forecasting_benchmark.benchmark.scoring import evaluation_io, family_evaluation, inference, intervals, scoring
from rec_forecasting_benchmark.benchmark.scoring import scoring_io

LOGGER = logging.getLogger("benchmark.scoring.night_mask")

ZENITH_LIMIT_DEGREES = 85.0
HOUR_CENTRE_OFFSET = pd.Timedelta(minutes=30)
TOST_CONFIDENCE = 0.90
READING_CONFIDENCE = inference.CONFIDENCE
GENERATION = scoring.GENERATION_TARGET
CLIMATOLOGY_ARM = "climatology_7d"
STRATUM_COLUMN = scoring_io.STRATUM_COLUMN
STRATA = ("all", "pv", "mixed")
DEFAULT_LEVELS = (scoring.LEVEL_24_72H, "1")
UNCHANGED, SHIFTED, UNDECIDED, UNDEFINED = "unchanged", "shifted", "undecided", "undefined"
VERDICTS = (UNCHANGED, SHIFTED, UNDECIDED, UNDEFINED)
MASKED_METRICS = ("mase", "mae", "rmse")
VIEW_ALL, VIEW_MASKED = "all_hours", "masked"


class MaskChangedTheSample(ValueError):
    """The daylight cut dropped an origin or lead day of a sample cell, or left arms with different hours"""


def solar_zenith_degrees(instants_utc, latitude: float, longitude: float) -> np.ndarray:
    """Solar zenith angle in degrees at `instants_utc` (tz-aware UTC), NOAA general solar position formulas
    (fractional year, equation of time, declination, true solar time); longitude positive east."""
    instants = pd.DatetimeIndex(instants_utc)
    if instants.tz is None:
        raise ValueError("solar_zenith_degrees needs tz-aware instants; stored timestamps are UTC")
    instants = instants.tz_convert("UTC")
    day_of_year = instants.dayofyear.to_numpy()
    hour = instants.hour.to_numpy() + instants.minute.to_numpy() / 60.0 + instants.second.to_numpy() / 3600.0
    year_angle = 2 * np.pi / 365.0 * (day_of_year - 1 + (hour - 12) / 24.0)
    equation_of_time = 229.18 * (0.000075 + 0.001868 * np.cos(year_angle) - 0.032077 * np.sin(year_angle)
                                 - 0.014615 * np.cos(2 * year_angle) - 0.040849 * np.sin(2 * year_angle))
    declination = (0.006918 - 0.399912 * np.cos(year_angle) + 0.070257 * np.sin(year_angle)
                   - 0.006758 * np.cos(2 * year_angle) + 0.000907 * np.sin(2 * year_angle)
                   - 0.002697 * np.cos(3 * year_angle) + 0.00148 * np.sin(3 * year_angle))
    true_solar_minutes = hour * 60.0 + equation_of_time + 4.0 * longitude
    hour_angle = np.radians(true_solar_minutes / 4.0 - 180.0)
    latitude_radians = np.radians(latitude)
    cosine_zenith = (np.sin(latitude_radians) * np.sin(declination)
                     + np.cos(latitude_radians) * np.cos(declination) * np.cos(hour_angle))
    return np.degrees(np.arccos(np.clip(cosine_zenith, -1.0, 1.0)))


def daylight_hours(hour_stamps, latitude: float, longitude: float,
                   zenith_limit: float = ZENITH_LIMIT_DEGREES) -> np.ndarray:
    """True where the sun is above `zenith_limit` degrees zenith at the hour centre (stored stamp + 30 min)"""
    centres = pd.DatetimeIndex(hour_stamps) + HOUR_CENTRE_OFFSET
    return solar_zenith_degrees(centres, latitude, longitude) < zenith_limit


def load_sites(path=None) -> pd.DataFrame:
    """community_id -> lat, lon from the sites table (`sites.csv` of the data root unless `path` is given)"""
    sites = data_loading.read_sites(path)
    return sites.rename(columns={"latitude": "lat", "longitude": "lon"}).set_index("community_id")[["lat", "lon"]]


class DaylightFilter:
    """Cell-table filter for `frame_filter`: keeps the rows of daylight hours of the cell's community.

    The decision depends on the community and the hour stamp only, so it keeps the same hours in every arm.
    """

    def __init__(self, sites: pd.DataFrame, zenith_limit: float = ZENITH_LIMIT_DEGREES):
        self.sites = sites
        self.zenith_limit = zenith_limit

    def __call__(self, frame: pd.DataFrame) -> pd.DataFrame:
        communities = frame.community_id.unique()
        if len(communities) != 1:
            raise ValueError(f"a cell table holds one community, got {sorted(communities.tolist())}")
        community = int(communities[0])
        if community not in self.sites.index:
            raise KeyError(f"community {community} has no coordinate in the site list; the mask is undefined for it")
        stamps = pd.DatetimeIndex(frame.time)
        if stamps.tz is None:
            raise ValueError("the `time` column is tz-naive; stored timestamps are UTC and must carry the zone")
        daylight = daylight_hours(stamps, self.sites.loc[community, "lat"], self.sites.loc[community, "lon"],
                                  self.zenith_limit)
        return frame[daylight]


def tost_verdict(low_log: float, high_log: float, margin: float = inference.RELEVANCE_MARGIN) -> str:
    """`unchanged` when the interval of the log shift lies inside +-log(1+margin) (that is [1/(1+m), 1+m] on the
    ratio scale), `shifted` when it lies entirely beyond one of the limits, `undecided` otherwise"""
    if not (math.isfinite(low_log) and math.isfinite(high_log)):
        return UNDEFINED
    bound = math.log1p(margin)
    if low_log >= -bound and high_log <= bound:
        return UNCHANGED
    if low_log > bound or high_log < -bound:
        return SHIFTED
    return UNDECIDED


def percentile_interval(draws: np.ndarray, confidence: float) -> tuple[float, float, int]:
    """Central percentile interval of the finite draws and their number; NaN limits when none is finite"""
    finite = draws[np.isfinite(draws)]
    if len(finite) == 0:
        return math.nan, math.nan, 0
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(finite, [tail, 1.0 - tail])
    return float(low), float(high), int(len(finite))


def paired_view_draws(sums_all: intervals.WeekSums, sums_masked: intervals.WeekSums, communities, cell_a: tuple,
                      cell_b: tuple, level: str, metric: str, blocks: np.ndarray, n_resamples: int,
                      seed: int) -> dict:
    """Mean log metric ratio per resample for both views on one draw of weather blocks and weeks.

    `communities` are the communities of the reading, `blocks` their weather blocks in that order. One call of
    `intervals.draw_counts` serves both views, so the difference per draw is the shift of the bootstrap
    distribution, not of two independent ones.
    """
    if not np.array_equal(sums_all.weeks, sums_masked.weeks):
        raise MaskChangedTheSample("the two views cover different ISO weeks")
    _, block_index = np.unique(blocks, return_inverse=True)
    n_blocks = int(block_index.max()) + 1
    n_weeks = len(sums_all.weeks)
    block_counts, week_counts = intervals.draw_counts(n_blocks, n_weeks, n_resamples, seed)
    days = intervals.level_days(level)
    means = {}
    for view, sums in ((VIEW_ALL, sums_all), (VIEW_MASKED, sums_masked)):
        means[view], _ = intervals.two_way_statistic(sums.side(communities, cell_a, metric),
                                                     sums.side(communities, cell_b, metric),
                                                     block_index, days, days, block_counts, week_counts, metric)
    return dict(all=means[VIEW_ALL], masked=means[VIEW_MASKED], shift=means[VIEW_MASKED] - means[VIEW_ALL],
                n_blocks=n_blocks)


def _sign(value: float) -> int:
    return int(np.sign(value)) if math.isfinite(value) else 0


def paired_reading(d_all: pd.Series, d_masked: pd.Series, draws: dict, margin: float) -> dict:
    """The reported columns of one contrast reading from the paired log ratios and the shared draws"""
    mean_all, mean_masked = float(d_all.mean()), float(d_masked.mean())
    shift = mean_masked - mean_all
    row = dict(n_communities=int(len(d_all)), n_blocks=draws["n_blocks"],
               ratio_all_hours=math.exp(mean_all), ratio_masked=math.exp(mean_masked), shift_ratio=math.exp(shift))
    for name, key in (("all_hours", "all"), ("masked", "masked")):
        low, high, _ = percentile_interval(draws[key], READING_CONFIDENCE)
        row[f"ci_low_{name}"], row[f"ci_high_{name}"] = math.exp(low), math.exp(high)
    low, high, used = percentile_interval(draws["shift"], TOST_CONFIDENCE)
    row.update(shift_ci_low=math.exp(low), shift_ci_high=math.exp(high), n_draws_used=used, margin=margin,
               verdict=tost_verdict(low, high, margin), sign_flip=_sign(mean_all) != _sign(mean_masked),
               n_a_lower_all_hours=int((d_all < 0).sum()), n_a_lower_masked=int((d_masked < 0).sum()),
               _shift_log=shift, _shift_draws=draws["shift"])
    return row


def with_sup_t(readings: pd.DataFrame, margin: float) -> pd.DataFrame:
    """`sup_t_low/high` and `verdict_sup_t` of the shift: one simultaneous 90 % band per (stratum, level, metric,
    n_blocks) over the readings that share communities, descriptive. Drops the draw columns."""
    readings = readings.copy()
    readings["sup_t_low"], readings["sup_t_high"], readings["verdict_sup_t"] = math.nan, math.nan, ""
    applicable = readings[~readings.not_applicable.astype(bool)]
    for _, group in applicable.groupby(["stratum", "lead_day", "metric", "n_blocks"], sort=False):
        draws = np.stack(group._shift_draws.to_list())
        band = intervals.sup_t_band_detailed(group._shift_log.to_numpy(dtype=float), draws, TOST_CONFIDENCE)
        readings.loc[group.index, "sup_t_low"] = np.exp(band.lower)
        readings.loc[group.index, "sup_t_high"] = np.exp(band.upper)
        readings.loc[group.index, "verdict_sup_t"] = [
            tost_verdict(low, high, margin) for low, high in zip(band.lower, band.upper)]
    return readings.drop(columns=["_shift_log", "_shift_draws"], errors="ignore")


def climatology_labels(family: family_evaluation.Family) -> list[str]:
    """Labels of the family's selectors whose arm is `climatology_7d`"""
    return [label for label, selector in family.selectors.items() if selector.arm == CLIMATOLOGY_ARM]


def without_absent_climatology(family: family_evaluation.Family, sources: dict, communities: list[int]
                               ) -> tuple[family_evaluation.Family, dict]:
    """The family without `climatology_7d` selectors whose cells are absent, and the status of the skill.

    A selector counts as absent when a community has no cell for it in its predictions directory. Contrasts and
    composites that name an absent selector go with it. Nothing replaces it.
    """
    declared = climatology_labels(family)
    if not declared:
        return family, dict(status="absent", reason=f"the family declares no selector with arm {CLIMATOLOGY_ARM}",
                            label="")
    missing = {}
    for label in declared:
        selector = family.selectors[label]
        grid_dir = pathlib.Path(sources[selector.source])
        try:
            index = family_evaluation._read_index(grid_dir)
            family_evaluation._selector_rows(index, selector, GENERATION, communities, grid_dir)
        except (evaluation_io.CommunityCoverageError, FileNotFoundError) as error:
            missing[label] = str(error)
    if not missing:
        return family, dict(status="present", reason="", label=declared[0])
    gone = set(missing)
    composites = {label: composite for label, composite in family.composites.items()
                  if not gone & set(composite.parts())}
    gone |= set(family.composites) - set(composites)
    reduced = dataclasses.replace(
        family, selectors={label: s for label, s in family.selectors.items() if label not in gone},
        composites=composites, contrasts=[c for c in family.contrasts if c.a not in gone and c.b not in gone])
    LOGGER.warning("climatology_7d cells are absent (%s); skill is not computed, nothing replaces it", missing)
    return reduced, dict(status="absent", reason="; ".join(missing.values()), label="")


def restrict_to_sample_keys(stats: pd.DataFrame, sample: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """The rows of `stats` for `labels` on the (community, target, origin) keys of `sample`"""
    keys = ["community_id", "target", "origin"]
    frame = stats[(stats.target == GENERATION) & stats.arm.isin(labels)]
    return frame.merge(sample[keys].drop_duplicates(), on=keys, how="inner").reset_index(drop=True)


def check_same_sample_cells(sample_all: pd.DataFrame, sample_masked: pd.DataFrame) -> None:
    """Every (cell, origin, lead day) of the all-hours sample must be present once on the mask, and the arms of
    one (community, origin, lead day) must have been left the same number of hours"""
    keys = scoring.cell_keys(sample_all) + ["origin", "lead_day"]
    expected = sample_all[keys].drop_duplicates()
    found = sample_masked[keys].drop_duplicates()
    merged = expected.merge(found.assign(_found=True), on=keys, how="left")
    lost = merged[merged._found.isna()]
    if len(lost) or len(found) != len(expected):
        raise MaskChangedTheSample(
            f"the daylight cut left {len(lost)} (cell, origin, lead day) keys of the all-hours sample without an "
            f"hour and {len(found) - len(expected) + len(lost)} keys that were not in it; first lost: "
            f"{lost.head(3).to_dict('records')}")
    hours = sample_masked.groupby(["community_id", "origin", "lead_day"], observed=True).n_hours.nunique()
    uneven = hours[hours > 1]
    if len(uneven):
        raise MaskChangedTheSample(f"arms hold different masked hours at {len(uneven)} (community, origin, lead "
                                   f"day) keys, e.g. {uneven.index[:3].tolist()}")


def stratum_communities(admitted: pd.DataFrame) -> dict[str, set[int]]:
    """Communities of each stratum by the frozen sample label, generation; `all` is every admitted one"""
    generation = admitted[admitted["admitted_generation"].astype(bool)]
    communities = {"all": {int(community) for community in generation.community_id}}
    for stratum in STRATA[1:]:
        communities[stratum] = {int(community)
                                for community in generation.loc[generation[STRATUM_COLUMN] == stratum, "community_id"]}
    return communities


def _same_communities(scores_all: pd.DataFrame, scores_masked: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both views on the communities the all-hours floor and degeneracy rules let in, logged when the
    mask loses one"""
    allowed = set(scores_all.community_id)
    lost = sorted(allowed - set(scores_masked.community_id))
    if lost:
        LOGGER.warning("communities %s have no masked score and leave both views", lost)
    keep = allowed & set(scores_masked.community_id)
    return scores_all[scores_all.community_id.isin(keep)], scores_masked[scores_masked.community_id.isin(keep)]


def contrast_readings(family: family_evaluation.Family, samples: dict, scores: dict, block_ids, strata: dict,
                      excluded: list[str], levels, margin: float) -> pd.DataFrame:
    """One row per (contrast, stratum, level, metric): ratios of both views, the TOST on their shift, flips"""
    rows = []
    sums_all, sums_masked = intervals.WeekSums(samples[VIEW_ALL]), intervals.WeekSums(samples[VIEW_MASKED])
    aliased = set(samples[VIEW_ALL].loc[samples[VIEW_ALL][scoring.ALIAS_COLUMN].fillna(False).astype(bool), "arm"])
    for contrast in family.contrasts:
        if contrast.role_on(GENERATION) == family_evaluation.IDENTITY_ROLE:
            continue
        metrics = [metric for metric in contrast.metrics if metric in MASKED_METRICS]
        gone = [label for label in (contrast.a, contrast.b) if label in excluded]
        checked = False
        for level in levels:
            for metric in metrics:
                base = dict(family=family.name, contrast=contrast.name, a=contrast.a, b=contrast.b, target=GENERATION,
                            lead_day=level, metric=metric)
                if gone:
                    rows.append(dict(base, stratum="all", not_applicable=True, n_communities=0,
                                     reason=f"5 % rule: {', '.join(gone)} above "
                                            f"{100 * scoring.MAX_FAILED_CELL_SHARE:.0f} % failed cells"))
                    continue
                if family_evaluation._is_alias_pair(family, contrast, aliased):
                    rows.append(dict(base, stratum="all", not_applicable=True, n_communities=0,
                                     reason=family_evaluation.ALIAS_REASON))
                    continue
                if not checked:
                    family_evaluation._check_seed_sets(samples[VIEW_ALL], family, contrast, GENERATION)
                    checked = True
                d = {view: family_evaluation._paired_d(scores[view], GENERATION, level, metric, contrast.a, contrast.b)
                     for view in (VIEW_ALL, VIEW_MASKED)}
                shared = d[VIEW_ALL].index.intersection(d[VIEW_MASKED].index)
                for stratum, members in strata.items():
                    communities = [community for community in shared if int(community) in members]
                    if not communities:
                        rows.append(dict(base, stratum=stratum, not_applicable=True, n_communities=0,
                                         reason="no community of the stratum is scored on both sides in both views"))
                        continue
                    d_all, d_masked = d[VIEW_ALL].loc[communities], d[VIEW_MASKED].loc[communities]
                    blocks = inference._blocks_for(d_all, block_ids)
                    draws = paired_view_draws(
                        sums_all, sums_masked, communities, (contrast.a, family.tier_of(contrast.a)),
                        (contrast.b, family.tier_of(contrast.b)), level, metric, blocks, family.n_resamples,
                        family.seed)
                    rows.append(dict(base, stratum=stratum, not_applicable=False, reason=None,
                                     **paired_reading(d_all, d_masked, draws, margin)))
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table = with_sup_t(table, margin)
    first = ["family", "contrast", "stratum", "target", "lead_day", "metric", "a", "b", "n_communities"]
    return table[first + [column for column in table.columns if column not in first]]


def _geometric_mean_by_label(scores: pd.DataFrame, level: str, metric: str, communities: set) -> pd.Series:
    frame = scores[(scores.lead_day == level) & scores.community_id.isin(communities)]
    by_community = frame.pivot_table(index="community_id", columns="arm", values=metric, aggfunc="first").dropna()
    return by_community.apply(lambda column: scoring.geometric_mean(column))


def rank_flips(scores: dict, strata: dict, levels, metrics) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank of every label by geometric mean metric over the communities scored for all labels, both views,
    and the label pairs whose order swaps. Returns (per-label table, per-reading summary)"""
    label_rows, summary_rows = [], []
    for stratum, members in strata.items():
        for level in levels:
            for metric in metrics:
                pooled = {view: _geometric_mean_by_label(scores[view], level, metric, members)
                          for view in (VIEW_ALL, VIEW_MASKED)}
                labels = sorted(set(pooled[VIEW_ALL].index) & set(pooled[VIEW_MASKED].index))
                if len(labels) < 2:
                    continue
                gm_all, gm_masked = pooled[VIEW_ALL][labels], pooled[VIEW_MASKED][labels]
                rank_all, rank_masked = gm_all.rank(method="min"), gm_masked.rank(method="min")
                for label in labels:
                    label_rows.append(dict(stratum=stratum, lead_day=level, metric=metric, label=label,
                                           geomean_all_hours=gm_all[label], geomean_masked=gm_masked[label],
                                           rank_all_hours=int(rank_all[label]), rank_masked=int(rank_masked[label]),
                                           rank_changed=bool(rank_all[label] != rank_masked[label])))
                swapped = [f"{first} / {second}" for position, first in enumerate(labels)
                           for second in labels[position + 1:]
                           if (gm_all[first] - gm_all[second]) * (gm_masked[first] - gm_masked[second]) < 0]
                summary_rows.append(dict(stratum=stratum, lead_day=level, metric=metric, n_labels=len(labels),
                                         n_pairs=len(labels) * (len(labels) - 1) // 2, n_swapped_pairs=len(swapped),
                                         swapped_pairs="; ".join(swapped)))
    return pd.DataFrame(label_rows), pd.DataFrame(summary_rows)


def r2_by_label(scores: dict, strata: dict, levels) -> pd.DataFrame:
    """Median across communities of the pooled R2 per label: all hours, and on the mask with the SST mean taken
    over the masked hours. Communities scored in both views only."""
    rows = []
    for stratum, members in strata.items():
        for level in levels:
            frames = {view: scores[view][(scores[view].lead_day == level) & scores[view].community_id.isin(members)]
                      .set_index(["arm", "community_id"]).r2 for view in (VIEW_ALL, VIEW_MASKED)}
            shared = frames[VIEW_ALL].index.intersection(frames[VIEW_MASKED].index)
            both = pd.DataFrame({view: frames[view].loc[shared] for view in frames}).dropna()
            for label, group in both.groupby(level="arm"):
                rows.append(dict(stratum=stratum, lead_day=level, label=label, n_communities=len(group),
                                 r2_median_all_hours=float(group[VIEW_ALL].median()),
                                 r2_median_masked=float(group[VIEW_MASKED].median()),
                                 sst_mean="over the masked hours"))
    return pd.DataFrame(rows)


def mask_channels(samples: dict, strata: dict, levels) -> pd.DataFrame:
    """Share of hours, of truth and of absolute error the mask removes, per stratum, level and label"""
    sums = {view: samples[view].groupby(["arm", "community_id", "lead_day"], observed=True)[
        ["n_hours", "sum_truth", "sum_abs_error"]].sum() for view in (VIEW_ALL, VIEW_MASKED)}
    rows = []
    for stratum, members in strata.items():
        for level in levels:
            days = [str(int(day)) for day in scoring.LEVEL_MEMBERS.get(level, (level,))]
            totals = {}
            for view, frame in sums.items():
                reset = frame.reset_index()
                reset = reset[reset.community_id.isin(members) & reset.lead_day.astype(str).isin(days)]
                totals[view] = reset.groupby("arm", observed=True)[["n_hours", "sum_truth", "sum_abs_error"]].sum()
            for label in totals[VIEW_ALL].index:
                full, kept = totals[VIEW_ALL].loc[label], totals[VIEW_MASKED].loc[label]
                rows.append(dict(
                    stratum=stratum, lead_day=level, label=label, hours_kept_share=kept.n_hours / full.n_hours,
                    truth_removed_share=1 - kept.sum_truth / full.sum_truth,
                    abs_error_removed_share=1 - kept.sum_abs_error / full.sum_abs_error))
    return pd.DataFrame(rows)


def climatology_skill(scores: dict, clim_label: str, strata: dict, levels) -> pd.DataFrame:
    """skill = 1 - geometric mean over communities of MAE_arm / MAE_climatology_7d, on the mask (primary) and over
    all hours (beside it), per label, stratum and level, on the communities scored for the label and the reference"""
    rows = []
    for view in (VIEW_MASKED, VIEW_ALL):
        for stratum, members in strata.items():
            for level in levels:
                frame = scores[view][(scores[view].lead_day == level) & scores[view].community_id.isin(members)]
                by_community = frame.pivot_table(index="community_id", columns="arm", values="mae", aggfunc="first")
                if clim_label not in by_community.columns:
                    continue
                for label in by_community.columns.drop(clim_label):
                    pair = by_community[[label, clim_label]].dropna()
                    ratio, used = scoring.geometric_mean_with_count(pair[label] / pair[clim_label])
                    rows.append(dict(view=view, stratum=stratum, lead_day=level, label=label, reference=clim_label,
                                     n_communities=used, mae_ratio_geomean=ratio, skill=1 - ratio))
    return pd.DataFrame(rows)


def per_community_table(scores: dict) -> pd.DataFrame:
    """MAE, RMSE, R2 and hours per (community, label, level), all hours next to masked, with the stratum"""
    columns = ["community_id", "arm", "lead_day"]
    values = ["mae", "rmse", "r2", "n_hours"]
    merged = scores[VIEW_ALL][columns + values].merge(
        scores[VIEW_MASKED][columns + values], on=columns, suffixes=("_all_hours", "_masked"), how="inner")
    strata = scores[VIEW_ALL].drop_duplicates("community_id").set_index("community_id")[STRATUM_COLUMN] \
        if STRATUM_COLUMN in scores[VIEW_ALL].columns else None
    if strata is not None:
        merged.insert(1, STRATUM_COLUMN, merged.community_id.map(strata))
    return merged


def measure_family(family: family_evaluation.Family, sources: dict, communities: list[int], admitted: pd.DataFrame,
                   block_ids, daylight_filter: DaylightFilter, common_start_setting: str,
                   denominators_csv: str | None, levels=DEFAULT_LEVELS, margin: float = inference.RELEVANCE_MARGIN
                   ) -> dict:
    """All tables of one family on generation, on all hours and on the daylight mask.

    Args:
        sources: source name -> grid-hash directory of the family's selectors.
        communities: generation community ids to read.
        admitted: admitted table with `community_id` and `generation_stratum` (the strata split).
        daylight_filter: the mask applied to the cell tables of the masked view.
        common_start_setting: `family` (the family's `common_start`), `none` or a date; `auto` is refused.
        denominators_csv: frozen denominator table, or None to compute from the series.
        levels: lead-day levels; `24-72h` = lead hours 24..71.

    Raises:
        ValueError: a family without generation target, or `auto` as common start.
        CommunityCoverageError: a community without a cell of a selector.
        SeedSetMismatchError: declared seeds a table lacks, or different seed sets on the sides of a contrast.
        MaskChangedTheSample: the daylight cut dropped an origin or lead day of a sample cell.
    """
    if GENERATION not in family.targets:
        raise ValueError(f"family {family.name} has no generation target; the night mask is generation only")
    family = dataclasses.replace(family, targets=(GENERATION,))
    family, skill_status = without_absent_climatology(family, sources, communities)
    setting = family.common_start if common_start_setting == "family" else common_start_setting
    if setting == evaluation_io.AUTO_START:
        raise ValueError("a family has no control arm to resolve --common_start auto; give none or a date")
    common_start = evaluation_io.resolve_common_start(setting, [], "")
    by_target = {GENERATION: communities}
    stats = {}
    for view, frame_filter in ((VIEW_ALL, None), (VIEW_MASKED, daylight_filter)):
        read, read_log = family_evaluation.read_family_statistics(family, sources, by_target,
                                                                  frame_filter=frame_filter)
        read = family_evaluation.with_composites(read, family)
        stats[view] = family_evaluation.restrict_to_start(read, common_start)
        if view == VIEW_ALL:
            all_read_log = read_log
    result = dict(read_log=all_read_log, common_start=common_start, climatology_skill_status=skill_status)
    failed_cells = family_evaluation.failed_shares_from_statistics(stats[VIEW_ALL])
    excluded = family_evaluation.excluded_labels(failed_cells, family, GENERATION)
    labels = [label for label in family.sample_labels() if label not in excluded]
    sample_all, report = family_evaluation.family_sample(stats[VIEW_ALL], labels, GENERATION)
    report["excluded"] = " ".join(excluded)
    result.update(failed_cells=failed_cells, sample_log=[report])
    if sample_all.empty:
        result["empty"] = True
        return result
    sample_masked = restrict_to_sample_keys(stats[VIEW_MASKED], sample_all, labels)
    check_same_sample_cells(sample_all, sample_masked)
    samples = {VIEW_ALL: sample_all, VIEW_MASKED: sample_masked}
    community_targets = [tuple(row) for row in stats[VIEW_ALL][["community_id", "target"]].drop_duplicates().itertuples(index=False)]
    denominators = scoring_io.load_denominators(community_targets, denominators_csv)
    scores = {view: family_evaluation.family_scores(sample, denominators, admitted) for view, sample in samples.items()}
    if scores[VIEW_ALL].empty or scores[VIEW_MASKED].empty:
        result["empty"] = True
        return result
    scores[VIEW_ALL], scores[VIEW_MASKED] = _same_communities(scores[VIEW_ALL], scores[VIEW_MASKED])
    members = stratum_communities(admitted)
    present = set(scores[VIEW_ALL].community_id)
    strata = {name: stratum_members & present for name, stratum_members in members.items()}
    metrics = sorted({metric for contrast in family.contrasts for metric in contrast.metrics
                      if metric in MASKED_METRICS})
    result["denominators"] = denominators
    result["readings"] = contrast_readings(family, samples, scores, block_ids, strata, excluded, levels, margin)
    result["rank_flips"], result["rank_swaps"] = rank_flips(scores, strata, levels, metrics)
    result["r2_by_label"] = r2_by_label(scores, strata, levels)
    result["mask_channels"] = mask_channels(samples, strata, levels)
    result["per_community"] = per_community_table(scores)
    if skill_status["status"] == "present":
        result["climatology_skill"] = climatology_skill(scores, skill_status["label"], strata, levels)
    result["strata_sizes"] = pd.DataFrame([dict(stratum=name, n_communities=len(stratum_members),
                                                community_ids=" ".join(map(str, sorted(stratum_members))))
                                           for name, stratum_members in strata.items()])
    return result
