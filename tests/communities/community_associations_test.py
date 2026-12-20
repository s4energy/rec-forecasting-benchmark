import numpy as np
import pandas as pd
import pytest

from rec_forecasting_benchmark.benchmark.communities import community_associations


def make_roster():
    rows = []
    for community_id in (1, 2, 3, 4):
        for arm, mae in (("timestral_209m", 1.0 * community_id), ("catboost", 2.0 * community_id),
                         ("lstm", 1.5 * community_id + 1)):
            rows.append(dict(community_id=community_id, target="consumption", arm=arm, tier="aifs", lead_day="24-72h",
                             mae=mae, control_mae=4.0, ratio=mae / 4.0))
        rows.append(dict(community_id=community_id, target="consumption", arm="catboost", tier="analysis",
                         lead_day="24-72h",
                         mae=99.0, control_mae=4.0, ratio=99.0 / 4.0))
    return pd.DataFrame(rows)


def test_roster_measures_keep_only_the_requested_tier_and_lead_day():
    measures = community_associations.roster_measures(make_roster(), "aifs", "24-72h", ["catboost"])
    assert list(measures.measure.unique()) == ["ratio:catboost"]
    assert measures.value.tolist() == [0.5, 1.0, 1.5, 2.0]


def test_roster_measures_refuse_an_arm_without_rows():
    with pytest.raises(KeyError):
        community_associations.roster_measures(make_roster(), "aifs", "24-72h", ["chronos2"])


def test_advantage_uses_the_best_trained_arm_of_each_community():
    advantage = community_associations.advantage_over_best_trained(
        make_roster(), "aifs", "24-72h", "timestral_209m", ["catboost", "lstm"])
    expected = [1.0 / min(2.0, 2.5), 2.0 / min(4.0, 4.0), 3.0 / min(6.0, 5.5), 4.0 / min(8.0, 7.0)]
    assert advantage.sort_values("community_id").value.tolist() == pytest.approx(expected)


def test_advantage_refuses_a_community_missing_a_trained_arm():
    roster = make_roster()
    roster = roster[~((roster.community_id == 2) & (roster.arm == "lstm"))]
    with pytest.raises(ValueError):
        community_associations.advantage_over_best_trained(roster, "aifs", "24-72h", "timestral_209m",
                                                           ["catboost", "lstm"])


def test_holm_adjustment_is_monotone_and_capped():
    adjusted = community_associations.holm_adjust(np.array([0.01, 0.04, 0.03, 0.5]))
    assert adjusted.tolist() == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert (adjusted <= 1).all()


def test_rank_associations_finds_a_perfect_ordering_and_refuses_unknown_communities():
    measures = community_associations.roster_measures(make_roster(), "aifs", "24-72h", ["catboost"])
    properties = pd.DataFrame(dict(community_id=[1, 2, 3, 4], size=[10, 20, 30, 40], noise=[3, 1, 4, 2]))
    table = community_associations.rank_associations(measures, properties, ["size", "noise"])
    size_row = table[table.property == "size"].iloc[0]
    assert size_row.spearman_rho == pytest.approx(1.0)
    assert size_row.n_communities == 4
    with pytest.raises(KeyError):
        community_associations.rank_associations(measures, properties[properties.community_id != 4], ["size"])
