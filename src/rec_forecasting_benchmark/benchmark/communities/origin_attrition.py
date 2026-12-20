"""Origin attrition per exclusion rule, from the skip records the benchmark cells store in their JSON sidecars.

The stored reason is the first failing check of the origin preparation in `cell_runner`, so the counts are a
sequential attrition: every candidate origin is counted once, under the first rule that removes it.
"""

import datetime

import pandas as pd

from rec_forecasting_benchmark.benchmark.run import cell_runner

TIMEZONE = "Europe/Vienna"
DEFAULT_PRIMARY_START = datetime.date(2025, 6, 4)
PERIOD_WHOLE = "whole"
PERIOD_PRIMARY = "primary"
PERIODS = (PERIOD_WHOLE, PERIOD_PRIMARY)
ROW_CANDIDATE = "candidate"
ROW_SCORED = "scored"
SKIP_PREFIX = "skipped_"

# order of the checks in cell_runner's origin preparation
SKIP_REASONS_IN_CHECK_ORDER = (
    cell_runner.SKIP_ORIGIN_NOT_IN_DATA,
    cell_runner.SKIP_HORIZON_BEYOND_DATA,
    cell_runner.SKIP_BEFORE_MIN_ORIGIN,
    cell_runner.SKIP_INSUFFICIENT_HISTORY,
    cell_runner.SKIP_TOO_FEW_TRAINING_ROWS,
    cell_runner.SKIP_NULL_TRUTH,
    cell_runner.SKIP_NULL_SEASONAL_SOURCE,
    cell_runner.SKIP_NULL_CLIMATOLOGY_SOURCE,
    cell_runner.SKIP_OUTAGE,
    cell_runner.SKIP_NULL_WEATHER,
    cell_runner.SKIP_FORECAST_GAP,
)
REASON_COLUMNS = tuple(SKIP_PREFIX + reason for reason in SKIP_REASONS_IN_CHECK_ORDER)
SUMMARY_COLUMNS = ["target", "tier", "period", "row", "total", "min", "max", "communities_affected"]


def local_dates(timestamps) -> pd.Series:
    """Europe/Vienna local calendar dates (datetime.date) of timestamps.

    Input: iterable or Series of timestamps, tz-aware (any zone) or ISO strings with offset, e.g.
    '2025-02-28 00:00:00+01:00'. Output: Series of datetime.date, same length and order, local zone Europe/Vienna.
    """
    converted = pd.to_datetime(pd.Series(list(timestamps)), utc=True).dt.tz_convert(TIMEZONE)
    return converted.dt.date


def attrition_of_cell(sidecar: dict, scored_origins: pd.Series,
                      primary_start: datetime.date = DEFAULT_PRIMARY_START) -> list[dict]:
    """Two attrition rows (period `whole` and `primary`) for one benchmark cell.

    sidecar: parsed cell JSON; `skipped_origins` = list of [origin timestamp string with offset, reason].
    scored_origins: Series of tz-aware origin timestamps (the Parquet `origin` column, one entry per forecast row;
    duplicates are collapsed to distinct origins). Origins are compared as Europe/Vienna local dates;
    `primary` keeps origins whose local date >= primary_start.
    Returns dicts with n_candidate, n_scored (counts of origins) and one `skipped_<reason>` count per
    SKIP_REASONS_IN_CHECK_ORDER entry (0 when absent). A reason outside that tuple raises ValueError.
    """
    scored_days = local_dates(scored_origins.drop_duplicates())
    skipped = sidecar.get("skipped_origins", [])
    skipped_days = local_dates([origin for origin, _ in skipped]) if skipped else pd.Series([], dtype=object)
    skipped_reasons = pd.Series([reason for _, reason in skipped], dtype=object)
    unknown = sorted(set(skipped_reasons) - set(SKIP_REASONS_IN_CHECK_ORDER))
    if unknown:
        raise ValueError(f"skip reasons without a column: {unknown}")
    rows = []
    for period in PERIODS:
        if period == PERIOD_PRIMARY:
            scored_mask = scored_days >= primary_start
            skipped_mask = (skipped_days >= primary_start) if len(skipped_days) else pd.Series([], dtype=bool)
        else:
            scored_mask = pd.Series(True, index=scored_days.index)
            skipped_mask = pd.Series(True, index=skipped_days.index)
        n_scored = int(scored_mask.sum())
        reasons = skipped_reasons[skipped_mask.values] if len(skipped_reasons) else skipped_reasons
        row = dict(period=period, n_candidate=n_scored + len(reasons), n_scored=n_scored)
        for reason in SKIP_REASONS_IN_CHECK_ORDER:
            row[SKIP_PREFIX + reason] = int((reasons == reason).sum())
        rows.append(row)
    return rows


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Per (target, tier, period, row): total over communities, min and max per community, communities with count > 0.

    table: one row per (community_id, target, tier, period) with n_candidate, n_scored and skipped_<reason> counts.
    Returns columns target, tier, period, row (candidate, each reason in check order, scored), total, min, max,
    communities_affected (number of community_id with count > 0).
    """
    counted = [("n_candidate", ROW_CANDIDATE)] + [(column, column[len(SKIP_PREFIX):]) for column in REASON_COLUMNS
                                                  if column in table.columns] + [("n_scored", ROW_SCORED)]
    records = []
    for (target, tier, period), group in table.groupby(["target", "tier", "period"], sort=True):
        per_community = group.groupby("community_id")
        for column, row_name in counted:
            counts = per_community[column].sum()
            records.append(dict(target=target, tier=tier, period=period, row=row_name, total=int(counts.sum()),
                                min=int(counts.min()), max=int(counts.max()),
                                communities_affected=int((counts > 0).sum())))
    return pd.DataFrame(records, columns=SUMMARY_COLUMNS)
