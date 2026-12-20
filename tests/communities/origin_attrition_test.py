import datetime

import pandas as pd
import pytest

from rec_forecasting_benchmark.benchmark.run import cell_runner
from rec_forecasting_benchmark.benchmark.communities import origin_attrition

PRIMARY_START = datetime.date(2025, 6, 4)


def make_sidecar(entries):
    return dict(skipped_origins=[[origin, reason] for origin, reason in entries])


def scored_series(*timestamps):
    return pd.Series(pd.to_datetime(list(timestamps), utc=True))


def rows_by_period(rows):
    return {row["period"]: row for row in rows}


def make_table(counts):
    records = []
    for community_id, target, tier, period, candidate, scored, reasons in counts:
        record = dict(community_id=community_id, target=target, tier=tier, period=period, n_candidate=candidate,
                      n_scored=scored, **{column: 0 for column in origin_attrition.REASON_COLUMNS})
        record.update({"skipped_" + reason: count for reason, count in reasons.items()})
        records.append(record)
    return pd.DataFrame(records)


def test_sequential_counts_per_reason_and_candidates_add_up():
    sidecar = make_sidecar([("2025-03-01 00:00:00+01:00", cell_runner.SKIP_INSUFFICIENT_HISTORY),
                            ("2025-03-02 00:00:00+01:00", cell_runner.SKIP_INSUFFICIENT_HISTORY),
                            ("2025-07-01 00:00:00+02:00", cell_runner.SKIP_NULL_TRUTH)])
    scored = scored_series("2025-07-02T00:00:00+02:00", "2025-07-03T00:00:00+02:00", "2025-07-04T00:00:00+02:00")
    whole = rows_by_period(origin_attrition.attrition_of_cell(sidecar, scored, PRIMARY_START))["whole"]
    assert whole["skipped_insufficient_history"] == 2
    assert whole["skipped_null_truth_in_horizon"] == 1
    assert whole["n_scored"] == 3
    assert whole["n_candidate"] == 6


def test_primary_filter_uses_local_date():
    sidecar = make_sidecar([("2025-06-03 00:00:00+02:00", cell_runner.SKIP_OUTAGE)])
    scored = scored_series("2025-06-03T22:00:00Z", "2025-06-02T22:00:00Z")
    rows = rows_by_period(origin_attrition.attrition_of_cell(sidecar, scored, PRIMARY_START))
    assert rows["primary"]["n_scored"] == 1
    assert rows["primary"]["skipped_outage_in_horizon"] == 0
    assert rows["whole"]["n_scored"] == 2
    assert rows["whole"]["skipped_outage_in_horizon"] == 1


def test_every_skip_reason_has_a_column_with_zero_when_absent():
    rows = origin_attrition.attrition_of_cell(make_sidecar([]), scored_series("2025-07-02T00:00:00+02:00"),
                                              PRIMARY_START)
    for row in rows:
        for reason in origin_attrition.SKIP_REASONS_IN_CHECK_ORDER:
            assert row["skipped_" + reason] == 0
    assert len(origin_attrition.SKIP_REASONS_IN_CHECK_ORDER) == 11


def test_duplicate_parquet_origins_count_once_and_unknown_reason_raises():
    scored = scored_series("2025-07-02T00:00:00+02:00", "2025-07-02T00:00:00+02:00")
    whole = rows_by_period(origin_attrition.attrition_of_cell(make_sidecar([]), scored, PRIMARY_START))["whole"]
    assert whole["n_scored"] == 1
    with pytest.raises(ValueError):
        origin_attrition.attrition_of_cell(make_sidecar([("2025-07-01 00:00:00+02:00", "made_up")]), scored,
                                           PRIMARY_START)


def test_summary_total_min_max_and_communities_affected():
    table = make_table([
        (1, "consumption", "analysis", "whole", 10, 7, {cell_runner.SKIP_OUTAGE: 3}),
        (2, "consumption", "analysis", "whole", 10, 10, {}),
        (3, "consumption", "analysis", "whole", 10, 5, {cell_runner.SKIP_OUTAGE: 5}),
    ])
    summary = origin_attrition.summarise(table)
    outage = summary[summary["row"] == cell_runner.SKIP_OUTAGE].iloc[0]
    assert (outage["total"], outage["min"], outage["max"], outage["communities_affected"]) == (8, 0, 5, 2)
    scored = summary[summary["row"] == "scored"].iloc[0]
    assert (scored["total"], scored["min"], scored["max"]) == (22, 5, 10)
    assert summary[summary["row"] == "candidate"].iloc[0]["total"] == 30


def test_summary_rows_run_from_candidate_through_the_reasons_in_check_order_to_scored():
    rows = []
    for target in ("consumption", "generation"):
        for period in ("whole", "primary"):
            rows.append((1, target, "analysis", period, 10, 7, {cell_runner.SKIP_OUTAGE: 1,
                                                                   cell_runner.SKIP_INSUFFICIENT_HISTORY: 2}))
    summary = origin_attrition.summarise(make_table(rows))
    shown = summary[summary["row"].isin([origin_attrition.ROW_CANDIDATE, origin_attrition.ROW_SCORED])
                    | (summary["total"] > 0)]
    block = shown[(shown["target"] == "consumption") & (shown["period"] == "whole")]
    assert block["row"].tolist() == [origin_attrition.ROW_CANDIDATE, cell_runner.SKIP_INSUFFICIENT_HISTORY,
                                     cell_runner.SKIP_OUTAGE, origin_attrition.ROW_SCORED]
    outage = block.set_index("row").loc[cell_runner.SKIP_OUTAGE]
    assert (outage["total"], outage["min"], outage["max"]) == (1, 1, 1)
