import pandas as pd
import pytest

from rec_forecasting_benchmark.benchmark.scoring import absolute_error_table


def scores_frame():
    rows = []
    for community_id in (1, 2):
        for arm, mae in (("xgboost", 10.0 * community_id), ("chronos2", 7.0 * community_id)):
            for lead_day, factor in (("1", 0.5), ("24-72h", 1.0)):
                for tier in ("aifs", "analysis"):
                    rows.append(dict(community_id=community_id, arm=arm, tier=tier, lead_day=lead_day,
                                     mae=mae * factor))
    return pd.DataFrame(rows)


def test_picks_tier_and_window_and_orders_arms():
    wide = absolute_error_table.absolute_mae_by_community(scores_frame(), ["chronos2", "xgboost"], "aifs")
    assert list(wide.columns) == ["chronos2", "xgboost"]
    assert wide.loc[2, "xgboost"] == 20.0 and wide.loc[1, "chronos2"] == 7.0


def test_missing_arm_raises():
    with pytest.raises(ValueError, match="arms not in the scores"):
        absolute_error_table.absolute_mae_by_community(scores_frame(), ["xgboost", "tirex2"], "aifs")


def test_missing_community_value_raises():
    frame = scores_frame()
    frame = frame[~((frame.community_id == 2) & (frame.arm == "chronos2"))]
    with pytest.raises(ValueError, match="without a value"):
        absolute_error_table.absolute_mae_by_community(frame, ["xgboost", "chronos2"], "aifs")


def test_duplicate_rows_raise():
    frame = pd.concat([scores_frame(), scores_frame()])
    with pytest.raises(ValueError, match="more than one row"):
        absolute_error_table.absolute_mae_by_community(frame, ["xgboost"], "aifs")


def test_community_codes_replace_the_index():
    wide = absolute_error_table.absolute_mae_by_community(scores_frame(), ["xgboost"], "aifs")
    coded = absolute_error_table.with_community_codes(wide, pd.DataFrame(dict(community_id=[1, 2], community_code=["S01", "S02"])))
    assert coded.index.tolist() == ["S01", "S02"] and coded.xgboost.tolist() == [10.0, 20.0]
    with pytest.raises(ValueError, match="without community code"):
        absolute_error_table.with_community_codes(wide, pd.DataFrame(dict(community_id=[1], community_code=["S01"])))


def strata_frame(mae_by_arm, mean_truth_by_community, tier="aifs"):
    rows = []
    for community_id, mean_truth in mean_truth_by_community.items():
        for arm, mae in mae_by_arm.items():
            rows.append(dict(community_id=community_id, arm=arm, tier=tier, stratum="24-71", stratum_kind="all_hours",
                             mean_truth=mean_truth, mae=mae * community_id))
            rows.append(dict(community_id=community_id, arm=arm, tier=tier, stratum="12", stratum_kind="local_hour",
                             mean_truth=999.0, mae=1.0))
    return pd.DataFrame(rows)


def test_normalised_mae_divides_by_evaluation_mean_truth():
    wide = absolute_error_table.absolute_mae_by_community(scores_frame(), ["chronos2", "xgboost"], "aifs")
    strata = strata_frame({"chronos2": 7.0, "xgboost": 10.0}, {1: 70.0, 2: 140.0})
    mean_truth = absolute_error_table.evaluation_mean_truth(strata, wide, "aifs")
    assert mean_truth.to_dict() == {1: 70.0, 2: 140.0}
    percent = absolute_error_table.normalised_mae_percent(wide, mean_truth)
    assert percent.loc[1, "chronos2"] == pytest.approx(10.0) and percent.loc[2, "xgboost"] == pytest.approx(100 * 20 / 140)


def test_strata_sample_other_than_scored_sample_raises():
    wide = absolute_error_table.absolute_mae_by_community(scores_frame(), ["chronos2", "xgboost"], "aifs")
    strata = strata_frame({"chronos2": 7.5, "xgboost": 10.0}, {1: 70.0, 2: 140.0})
    with pytest.raises(ValueError, match="not the scored sample"):
        absolute_error_table.evaluation_mean_truth(strata, wide, "aifs")


def test_mean_truth_differing_between_arms_raises():
    wide = absolute_error_table.absolute_mae_by_community(scores_frame(), ["chronos2", "xgboost"], "aifs")
    strata = strata_frame({"chronos2": 7.0, "xgboost": 10.0}, {1: 70.0, 2: 140.0})
    strata.loc[(strata.arm == "xgboost") & (strata.community_id == 1) & (strata.stratum_kind == "all_hours"), "mean_truth"] = 71.0
    with pytest.raises(ValueError, match="differs between arms"):
        absolute_error_table.evaluation_mean_truth(strata, wide, "aifs")


def test_missing_strata_arm_raises():
    wide = absolute_error_table.absolute_mae_by_community(scores_frame(), ["chronos2", "xgboost"], "aifs")
    strata = strata_frame({"chronos2": 7.0}, {1: 70.0, 2: 140.0})
    with pytest.raises(ValueError, match="no strata rows"):
        absolute_error_table.evaluation_mean_truth(strata, wide, "aifs")


def test_family_scores_take_the_control_from_control_mae():
    roster = pd.DataFrame({"community_id": [1, 1, 1], "arm": ["lstm", "climatology_7d", "lstm"],
                           "tier": ["aifs", "aifs", "aifs"], "lead_day": ["24-72h", "24-72h", "1"],
                           "mae": [4.46, 7.27, 3.0], "control_mae": [8.95, 8.95, 6.0]})
    frame = absolute_error_table.family_scores(roster, "seasonal_naive_168")
    wide = absolute_error_table.absolute_mae_by_community(frame, ["seasonal_naive_168", "lstm", "climatology_7d"], "aifs")
    assert wide.loc[1].tolist() == [8.95, 4.46, 7.27]


def test_family_scores_reject_differing_control_mae():
    roster = pd.DataFrame({"community_id": [1, 1], "arm": ["lstm", "tft"], "tier": ["aifs", "aifs"],
                           "lead_day": ["24-72h", "24-72h"], "mae": [4.4, 4.9], "control_mae": [8.95, 8.91]})
    with pytest.raises(ValueError):
        absolute_error_table.family_scores(roster, "seasonal_naive_168")
