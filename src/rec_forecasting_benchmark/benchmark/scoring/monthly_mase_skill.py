"""MAE, MASE and skill against the weekly naive per (community, target, arm, tier, month) for the month heatmaps.

Sibling of `monthly_scores.py` (pooled R^2): same preprocessing
(`scoring.prepare_predictions`: null truth excluded, generation clipped at 0), same month key
(Europe/Vienna year-month of the origin, or 1-12), same failed-origin and common-origin restriction
(`monthly_scores.restrict_to_common_origins`), lead hours 24-71 only. Cells are reduced to per-origin
sufficient statistics first (`origin_error_statistics`), so the hourly rows of more than one cell are
never held at once (`read_indexed_error_statistics`).
"""

import logging
import pathlib

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import evaluation_io, monthly_scores, scoring
from rec_forecasting_benchmark.benchmark.run import persistence

LOGGER = logging.getLogger("benchmark.scoring.monthly_mase_skill")

LAST_LEAD_HOUR = 71
LEAD_DAYS = (2, 3)
LEAD_DAY_SPLIT_HOUR = 48
ERROR_STATISTIC_COLUMNS = [f"{name}_day{day}" for day in LEAD_DAYS for name in ("n_hours", "sum_absolute_error")]
DENOMINATOR_COLUMNS = ["community_id", "target", "denominator", "passes_floor"]
OUTPUT_COLUMNS = monthly_scores.GROUP_COLUMNS + [
    monthly_scores.MONTH_COLUMN, "mae_kwh", "reference_mae_kwh", "mase", "skill", "passes_floor", "n_origins",
    "n_hours", "n_seeds"]


def origin_error_statistics(predictions: pd.DataFrame, month_key: str = monthly_scores.YEAR_MONTH) -> pd.DataFrame:
    """Per (cell, origin): month, hours and absolute error sums of lead day 2 (hours 24-47) and 3 (48-71), failed hours

    Parallel to `monthly_scores.origin_month_statistics` (same preprocessing, keys and failed count over
    all lead hours); the squared-error statistics of that function are not carried.
    """
    if month_key not in monthly_scores.MONTH_KEYS:
        raise ValueError(f"month_key must be one of {monthly_scores.MONTH_KEYS}, got {month_key!r}")
    frame = scoring.prepare_predictions(predictions)
    keys = monthly_scores.cell_columns(frame)
    failed = (frame[scoring.FAILED_COLUMN].fillna(False).astype(bool) if scoring.FAILED_COLUMN in frame.columns
              else pd.Series(False, index=frame.index))
    frame = frame.assign(origin=pd.to_datetime(frame.origin, utc=True), failed_hour=failed.astype(int))
    failed_hours = frame.groupby(keys + ["origin"], observed=True)["failed_hour"].sum().rename(
        scoring.FAILED_HOURS_COLUMN)
    scored = frame[(frame.lead_hour >= monthly_scores.FIRST_LEAD_HOUR) & (frame.lead_hour <= LAST_LEAD_HOUR)]
    scored = scored.assign(absolute_error=(scored.prediction - scored.truth).abs(),
                           scored_lead_day=np.where(scored.lead_hour < LEAD_DAY_SPLIT_HOUR, LEAD_DAYS[0],
                                                    LEAD_DAYS[1]))
    pieces = []
    for day in LEAD_DAYS:
        pieces.append(scored[scored.scored_lead_day == day].groupby(keys + ["origin"], observed=True).agg(
            **{f"n_hours_day{day}": ("truth", "count"),
               f"sum_absolute_error_day{day}": ("absolute_error", "sum")}))
    statistics = pd.concat(pieces, axis=1).reindex(failed_hours.index).fillna(0).join(failed_hours).reset_index()
    local_origin = statistics.origin.dt.tz_convert(scoring.LOCAL_TIMEZONE)
    statistics[monthly_scores.MONTH_COLUMN] = (local_origin.dt.strftime("%Y-%m")
                                               if month_key == monthly_scores.YEAR_MONTH else local_origin.dt.month)
    return statistics


def read_indexed_error_statistics(grid_dir: pathlib.Path, index_rows: pd.DataFrame,
                                  month_key: str = monthly_scores.YEAR_MONTH) -> pd.DataFrame:
    """`origin_error_statistics` of the cells of `index_rows`, one table at a time

    `alias` rows reuse the statistics of their source with the tier relabelled; the source `run` rows
    stay in the result with their own tier.
    """
    grid_dir = pathlib.Path(grid_dir)
    by_cell, parts = {}, []
    for row in index_rows[index_rows.status == evaluation_io.RUN_STATUS].itertuples():
        path = evaluation_io._resolve_table(grid_dir, row.path)
        if evaluation_io.QUARANTINE_DIR in path.parts:
            LOGGER.warning("cell %s lives in the quarantine and is skipped", row.cell_id)
            continue
        frame, _ = persistence.read_cell(path)
        by_cell[row.cell_id] = origin_error_statistics(frame, month_key)
        parts.append(by_cell[row.cell_id])
    for row in index_rows[index_rows.status == evaluation_io.ALIAS_STATUS].itertuples():
        source = by_cell.get(row.alias_of)
        if source is None:
            LOGGER.warning("alias %s points at %s, which was not read; skipped", row.cell_id, row.alias_of)
            continue
        parts.append(source.assign(tier=row.tier))
    if not parts:
        return pd.DataFrame(columns=monthly_scores.GROUP_COLUMNS + ["origin", monthly_scores.MONTH_COLUMN]
                            + ERROR_STATISTIC_COLUMNS + [scoring.FAILED_HOURS_COLUMN])
    return pd.concat(parts, ignore_index=True)


def read_denominators(path_or_table) -> pd.DataFrame:
    """The `denominators.csv` table reduced to community_id, target, denominator, passes_floor (bool)"""
    table = pd.read_csv(path_or_table) if not isinstance(path_or_table, pd.DataFrame) else path_or_table
    missing = set(DENOMINATOR_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"denominators table lacks columns {sorted(missing)}")
    table = table[DENOMINATOR_COLUMNS].drop_duplicates(["community_id", "target"]).copy()
    table["passes_floor"] = table.passes_floor.map(lambda value: str(value).strip().lower() in ("true", "1", "1.0"))
    return table


def mase_skill_from_statistics(statistics: pd.DataFrame, denominators: pd.DataFrame | None,
                               reference_arm: str | None = None) -> pd.DataFrame:
    """MAE, MASE and skill per (community_id, target, arm, tier, month) from `origin_error_statistics` rows.

    Units: `mae_kwh`, `reference_mae_kwh` in kWh per hour. Month: Europe/Vienna year-month of the forecast
    origin ("YYYY-MM"; 1-12 with `month_key="calendar_month"`). Only lead hours 24-71 enter.
    MAE of a month: absolute errors pooled within lead day 2 and within lead day 3 over all (origin, hour)
    pairs of the month, then the arithmetic mean of the two lead-day MAEs (NaN if a lead day has no hours).
    Every seed is scored separately; `mae_kwh` is the arithmetic mean over seeds, MASE and skill derive from
    it.
    Sample: all cells in `statistics`; failed origins are removed from every cell, then only origins
    every cell produced remain, per (community_id, target). Arm and reference cells therefore share their
    origins, and MASE and skill score identical ones. Without `reference_arm` the sample is that of the
    arms present.
    `mase = mae_kwh / denominator` with the fixed per-(community_id, target) denominator of `denominators`
    (columns community_id, target, denominator, passes_floor); NaN where `passes_floor` is False or the
    denominator is not positive, never a substitute. `skill = 1 - mae_kwh / reference_mae_kwh`
    (positive = better than the reference), also where the floor fails; NaN where the reference has no
    cell or its MAE is 0. The reference arm's own rows are returned (skill 0).
    Columns: community_id, target, arm, tier, month, mae_kwh, reference_mae_kwh, mase, skill, passes_floor,
    n_origins, n_hours (both lead days, first seed), n_seeds. A (community_id, target) without a denominator row
    raises; `denominators=None` (skill only) leaves `mase` NaN and `passes_floor` False.
    """
    if denominators is None:
        table = statistics[["community_id", "target"]].drop_duplicates().assign(denominator=np.nan, passes_floor=False)
    else:
        table = read_denominators(denominators)
        present = statistics[["community_id", "target"]].drop_duplicates()
        unknown = present.merge(table[["community_id", "target"]], how="left", indicator=True)
        unknown = unknown[unknown._merge == "left_only"]
        if not unknown.empty:
            raise ValueError(f"no denominator for (community_id, target): "
                             f"{unknown[['community_id', 'target']].values.tolist()}")
    common = monthly_scores.restrict_to_common_origins(statistics)
    keys = monthly_scores.cell_columns(common) + [monthly_scores.MONTH_COLUMN]
    pooled = common.groupby(keys, observed=True).agg(
        **{column: (column, "sum") for column in ERROR_STATISTIC_COLUMNS},
        n_origins=("origin", "nunique")).reset_index()
    day_maes = []
    for day in LEAD_DAYS:
        hours = pooled[f"n_hours_day{day}"]
        day_maes.append(pooled[f"sum_absolute_error_day{day}"] / hours.where(hours > 0))
    pooled["mae_kwh"] = (day_maes[0] + day_maes[1]) / 2.0
    pooled["n_hours"] = pooled[[f"n_hours_day{day}" for day in LEAD_DAYS]].sum(axis=1)
    group_keys = monthly_scores.GROUP_COLUMNS + [monthly_scores.MONTH_COLUMN]
    seed_mean = pooled.groupby(group_keys, observed=True).agg(
        mae_kwh=("mae_kwh", lambda values: values.mean(skipna=False)), n_origins=("n_origins", "first"),
        n_hours=("n_hours", "first"), n_seeds=("mae_kwh", "size")).reset_index()
    result = seed_mean.merge(table, on=["community_id", "target"], how="left")
    result["mase"] = (result.mae_kwh / result.denominator).where(result.passes_floor & (result.denominator > 0))
    if reference_arm is None:
        result["reference_mae_kwh"] = np.nan
    else:
        reference = (seed_mean[seed_mean.arm == reference_arm]
                     [["community_id", "target", "tier", monthly_scores.MONTH_COLUMN, "mae_kwh"]]
                     .rename(columns={"mae_kwh": "reference_mae_kwh"}))
        result = result.merge(reference, on=["community_id", "target", "tier", monthly_scores.MONTH_COLUMN], how="left")
        absent = result[result.reference_mae_kwh.isna()][["community_id", "target", "tier"]].drop_duplicates()
        if not absent.empty:
            LOGGER.warning("no reference cell %s for (community_id, target, tier) %s; skill is NaN", reference_arm,
                           absent.values.tolist())
    result["skill"] = 1.0 - result.mae_kwh / result.reference_mae_kwh.where(result.reference_mae_kwh > 0)
    return result[OUTPUT_COLUMNS].sort_values(group_keys, kind="stable").reset_index(drop=True)


