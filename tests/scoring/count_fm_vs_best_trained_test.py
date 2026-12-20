"""Per-community comparison of the foundation models against the best trained model."""

import pandas as pd
import pytest

from scripts.evaluation import count_fm_vs_best_trained_per_community as count_fm

RATIOS = {1: dict(xgboost=0.8, lstm=0.9, chronos2=0.7, tirex2=0.75, timestral_209m=0.6, seasonal_naive_168=1.0),
          2: dict(xgboost=0.7, lstm=0.6, chronos2=0.65, tirex2=0.5, timestral_209m=0.55, seasonal_naive_168=1.0)}


def roster(lead_day="24-72h"):
    return pd.DataFrame([dict(community_id=community_id, target=target, tier="aifs", lead_day=lead_day, arm=arm,
                              ratio=ratio) for community_id, arms in RATIOS.items() for arm, ratio in arms.items()
                         for target in count_fm.TARGETS])


def test_best_trained_excludes_reference_and_foundation_models():
    per_community = count_fm.compare_per_community(roster())
    first = per_community[(per_community.community_id == 1) & (per_community.target == "consumption")].iloc[0]
    assert first.best_trained_arm == "xgboost" and first.best_trained == pytest.approx(0.8)
    assert first.margin == pytest.approx(0.6 / 0.8)


def test_summary_counts_and_largest_margin():
    summary = count_fm.summarise(count_fm.compare_per_community(roster()))
    row = summary[summary.target == "generation"].iloc[0]
    assert row.n_communities == 2 and row.best_fm_beats_best_trained == 2
    assert row.every_fm_beats_best_trained == 1
    assert row.chronos2_beats_best_trained == 1
    assert row.largest_margin_community_id == 2 and row.largest_margin_best_trained_arm == "lstm"


def test_entrypoint_writes_both_tables(tmp_path):
    for target in count_fm.TARGETS:
        directory = tmp_path / "scores" / target / "common_origins" / "breakdown"
        directory.mkdir(parents=True)
        table = pd.concat([roster(), roster(lead_day="1")])
        table[table.target == target].to_csv(directory / "per_community_roster.csv", index=False)
    assert count_fm.main(["--scores_dir", str(tmp_path / "scores"), "--output_dir", str(tmp_path / "out")]) == 0
    assert len(pd.read_csv(tmp_path / "out" / "fm_vs_best_trained_per_community.csv")) == 4
    assert len(pd.read_csv(tmp_path / "out" / "fm_vs_best_trained_summary.csv")) == 2


def test_trained_arms_are_taken_per_target():
    """An arm of one target only (SARIMAX for consumption) neither raises on the other target nor enters it"""
    table = roster()
    sarimax = table[(table.target == "consumption") & (table.arm == "xgboost")].assign(arm="sarimax", ratio=0.4)
    per_community = count_fm.compare_per_community(pd.concat([table, sarimax], ignore_index=True))
    consumption = per_community[per_community.target == "consumption"]
    generation = per_community[per_community.target == "generation"]
    assert set(consumption.best_trained_arm) == {"sarimax"}
    assert "sarimax" not in set(generation.best_trained_arm)
    assert generation.set_index("community_id").best_trained.to_dict() == pytest.approx({1: 0.8, 2: 0.6})
