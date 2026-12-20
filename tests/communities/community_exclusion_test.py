import numpy as np
import pandas as pd
import pytest

from rec_forecasting_benchmark.benchmark.communities import community_exclusion


def roster_rows():
    rows = []
    ratios = {"timestral_209m": [0.5, 0.6, 0.4], "catboost": [0.8, 0.9, 0.7], "lstm": [0.85, 1.2, 0.75]}
    for arm, values in ratios.items():
        for community_id, ratio in zip([1, 2, 3], values):
            rows.append({"community_id": community_id, "target": "consumption", "arm": arm, "tier": "aifs",
                         "lead_day": "24-72h",
                         "mae": ratio * 10.0, "control_mae": 10.0, "ratio": ratio})
    return pd.DataFrame(rows)


def test_geomean_without_nothing_uses_all_communities():
    result = community_exclusion.roster_geomean_without(roster_rows(), "aifs", "24-72h", [])
    timestral = result[result.arm == "timestral_209m"].iloc[0]
    assert timestral.n_communities == 3
    assert timestral.geomean_ratio == pytest.approx(np.exp(np.log([0.5, 0.6, 0.4]).mean()))


def test_geomean_without_drops_excluded_communities():
    result = community_exclusion.roster_geomean_without(roster_rows(), "aifs", "24-72h", [1, 2])
    lstm = result[result.arm == "lstm"].iloc[0]
    assert lstm.n_communities == 1
    assert lstm.geomean_ratio == pytest.approx(0.75)
    assert lstm.n_below_one == 1


def test_below_one_counts_only_ratios_under_one():
    result = community_exclusion.roster_geomean_without(roster_rows(), "aifs", "24-72h", [])
    assert result[result.arm == "lstm"].iloc[0].n_below_one == 2


def test_foundation_compared_with_lowest_trained_mae_per_community():
    roster = roster_rows()
    roster.loc[(roster.arm == "catboost") & (roster.community_id == 3), "mae"] = 3.0
    result = community_exclusion.foundation_lower_than_best_trained(
        roster, "aifs", "24-72h", ["timestral_209m"], ["catboost", "lstm"], [])
    assert result.iloc[0].n_communities == 3
    assert result.iloc[0].n_lower_than_best_trained == 2


def test_missing_arm_is_an_error_not_a_silent_skip():
    with pytest.raises(ValueError):
        community_exclusion.foundation_lower_than_best_trained(
            roster_rows(), "aifs", "24-72h", ["timestral_209m"], ["xgboost"], [])


def test_unknown_lead_day_is_an_error():
    with pytest.raises(KeyError):
        community_exclusion.roster_geomean_without(roster_rows(), "aifs", "1", [])
