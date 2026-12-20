"""Pooled R^2 per (community, target, arm, tier, calendar month) for a diagnostic month heatmap.

The month heatmaps show the skill against the seasonal naive forecast (`monthly_mase_skill.py`).

This table is the pooled R^2, `1 - sum (truth - pred)^2 / sum (truth - mean truth)^2` over all (origin, hour)
pairs of a month, as everywhere else in the benchmark (not a mean or median of per-origin R^2). The month key
defaults to the Europe/Vienna calendar year-month of the forecast origin ("2025-06"; stored timestamps are UTC),
so the same calendar month of two years stays two columns; `month_key="calendar_month"` gives 1-12 and pools the
years. Only lead hours 24-71 enter, as in the headline scores.
Generation predictions are clipped at 0 and failed origins are removed from every cell of a
(community, target) (`scoring.prepare_predictions`, `scoring.failed_sample_keys`); the remaining
sample is restricted to the origins every cell passed has produced.

Cells are reduced to sufficient statistics per origin first (`origin_month_statistics`), so the
hourly rows of more than one cell are never held at once (`read_indexed_origin_month_statistics`).
Several seeds of a cell are scored separately and averaged in R^2.
"""

import logging
import pathlib

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import evaluation_io, scoring
from rec_forecasting_benchmark.benchmark.run import persistence

LOGGER = logging.getLogger("benchmark.scoring.monthly_scores")

FIRST_LEAD_HOUR = 24
MONTH_COLUMN = "month"
GROUP_COLUMNS = ["community_id", "target", "arm", "tier"]
OPTIONAL_CELL_COLUMNS = ["window", scoring.NORMALISATION_COLUMN, "seed"]
YEAR_MONTH = "year_month"
CALENDAR_MONTH = "calendar_month"
MONTH_KEYS = (YEAR_MONTH, CALENDAR_MONTH)
STATISTIC_COLUMNS = ["n_hours", "sum_squared_error", "sum_truth", "sum_squared_truth", scoring.FAILED_HOURS_COLUMN]
OUTPUT_COLUMNS = GROUP_COLUMNS + [MONTH_COLUMN, "r2", "n_origins", "n_hours", "n_seeds"]


def cell_columns(frame: pd.DataFrame) -> list[str]:
    """`GROUP_COLUMNS` plus the optional cell columns (window, normalisation, seed) present in `frame`"""
    return GROUP_COLUMNS + [column for column in OPTIONAL_CELL_COLUMNS if column in frame.columns]


def origin_month_statistics(predictions: pd.DataFrame, month_key: str = YEAR_MONTH) -> pd.DataFrame:
    """Per (cell, origin): month, hours, squared error and truth sums of lead hours >= 24, failed hours.

    The failed count is taken over all lead hours of the origin, so an origin whose failure is only
    visible in the first day is still marked.
    """
    if month_key not in MONTH_KEYS:
        raise ValueError(f"month_key must be one of {MONTH_KEYS}, got {month_key!r}")
    frame = scoring.prepare_predictions(predictions)
    origin = pd.to_datetime(frame.origin, utc=True)
    keys = cell_columns(frame)
    failed = (frame[scoring.FAILED_COLUMN].fillna(False).astype(bool) if scoring.FAILED_COLUMN in frame.columns
              else pd.Series(False, index=frame.index))
    frame = frame.assign(origin=origin, failed_hour=failed.astype(int))
    failed_hours = frame.groupby(keys + ["origin"], observed=True)["failed_hour"].sum().rename(
        scoring.FAILED_HOURS_COLUMN)
    scored = frame[frame.lead_hour >= FIRST_LEAD_HOUR]  # lead hours 24..71 only
    scored = scored.assign(squared_error=(scored.prediction - scored.truth) ** 2,
                           squared_truth=scored.truth ** 2)
    statistics = scored.groupby(keys + ["origin"], observed=True).agg(
        n_hours=("truth", "count"), sum_squared_error=("squared_error", "sum"), sum_truth=("truth", "sum"),
        sum_squared_truth=("squared_truth", "sum")).reset_index()
    statistics = statistics.merge(failed_hours.reset_index(), on=keys + ["origin"], how="right")
    statistics[STATISTIC_COLUMNS[:-1]] = statistics[STATISTIC_COLUMNS[:-1]].fillna(0)
    # stored origins are UTC; the month is the Europe/Vienna calendar month of the origin
    local_origin = statistics.origin.dt.tz_convert(scoring.LOCAL_TIMEZONE)
    statistics[MONTH_COLUMN] = (local_origin.dt.strftime("%Y-%m") if month_key == YEAR_MONTH
                                else local_origin.dt.month)
    return statistics


def read_indexed_origin_month_statistics(grid_dir: pathlib.Path, index_rows: pd.DataFrame,
                                         month_key: str = YEAR_MONTH) -> pd.DataFrame:
    """`origin_month_statistics` of the cells of `index_rows` (`run` rows; `alias` rows relabel the tier)"""
    grid_dir = pathlib.Path(grid_dir)
    by_cell, parts = {}, []
    for row in index_rows[index_rows.status == evaluation_io.RUN_STATUS].itertuples():
        path = evaluation_io._resolve_table(grid_dir, row.path)
        if evaluation_io.QUARANTINE_DIR in path.parts:
            LOGGER.warning("cell %s lives in the quarantine and is skipped", row.cell_id)
            continue
        frame, _ = persistence.read_cell(path)
        by_cell[row.cell_id] = origin_month_statistics(frame, month_key)
        parts.append(by_cell[row.cell_id])
    for row in index_rows[index_rows.status == evaluation_io.ALIAS_STATUS].itertuples():
        source = by_cell.get(row.alias_of)
        if source is None:
            LOGGER.warning("alias %s points at %s, which was not read; skipped", row.cell_id, row.alias_of)
            continue
        parts.append(source.assign(tier=row.tier))
    if not parts:
        return pd.DataFrame(columns=GROUP_COLUMNS + ["origin", MONTH_COLUMN] + STATISTIC_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def restrict_to_common_origins(statistics: pd.DataFrame) -> pd.DataFrame:
    """Per (community_id, target): origins present in every cell and failed in none"""
    kept = []
    for _, group in statistics.groupby(["community_id", "target"], observed=True, sort=True):
        keys = cell_columns(group)
        n_cells = len(group[keys].drop_duplicates())
        failed = scoring.failed_sample_keys(group, ["origin"])
        group = scoring.without_keys(group, failed)
        present = group.groupby("origin", observed=True).size()
        common = present[present == n_cells].index
        kept.append(group[group.origin.isin(common)])
    if not kept:
        return statistics.iloc[0:0]
    return pd.concat(kept, ignore_index=True)


def pooled_r2_from_statistics(statistics: pd.DataFrame) -> pd.DataFrame:
    """Pooled R^2 per cell and month on the common origins, then the mean over seeds (columns `OUTPUT_COLUMNS`)"""
    common = restrict_to_common_origins(statistics)
    keys = cell_columns(common) + [MONTH_COLUMN]
    pooled = common.groupby(keys, observed=True).agg(
        n_hours=("n_hours", "sum"), sum_squared_error=("sum_squared_error", "sum"),
        sum_truth=("sum_truth", "sum"), sum_squared_truth=("sum_squared_truth", "sum"),
        n_origins=("origin", "nunique")).reset_index()
    # pooled R^2: one total sum of squares over all hours of the month, not a mean of per-origin R^2
    total_variation = pooled.sum_squared_truth - pooled.sum_truth ** 2 / pooled.n_hours
    pooled["r2"] = 1.0 - pooled.sum_squared_error / total_variation.where(total_variation > 0)
    group_keys = GROUP_COLUMNS + [MONTH_COLUMN]
    seed_mean = pooled.groupby(group_keys, observed=True).agg(
        r2=("r2", "mean"), n_origins=("n_origins", "first"), n_hours=("n_hours", "first"),
        n_seeds=("r2", "size")).reset_index()
    return seed_mean[OUTPUT_COLUMNS].sort_values(group_keys, kind="stable").reset_index(drop=True)


