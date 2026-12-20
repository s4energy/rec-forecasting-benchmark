"""Secondary metrics: scale-free ratios to the seasonal naive, geometric means over communities, medians,
seed spread, and the build_secondary_metrics entry point."""

import numpy as np
import pandas as pd
import pytest
from rec_forecasting_benchmark.benchmark.scoring import secondary_metrics
from scripts.evaluation import build_secondary_metrics

CELL = dict(target="generation", tier="aifs", window="26w", normalisation="raw", lead_day="24-72h")


def synthetic_scores(with_seeds: bool = False) -> pd.DataFrame:
    rows = []
    for community_id, scale in ((1, 1.0), (2, 4.0)):
        rows.append(dict(community_id=community_id, arm="seasonal_naive_168", seed=1, mae=2.0 * scale, rmse=4.0 * scale,
                         r2=0.5, **CELL))
        rows.append(dict(community_id=community_id, arm="model_a", seed=1, mae=1.0 * scale, rmse=1.0 * scale,
                         r2=0.8 if community_id == 1 else 0.9, **CELL))
        if with_seeds:
            rows.append(dict(community_id=community_id, arm="model_a", seed=2, mae=1.5 * scale, rmse=1.0 * scale,
                             r2=0.8, **CELL))
    return pd.DataFrame(rows)


def test_relative_metric_is_scale_free_geometric_mean():
    result = secondary_metrics.geometric_mean_relative(synthetic_scores(), "rmse")
    model = result[result.arm == "model_a"].iloc[0]
    assert model.avg_rel_rmse == pytest.approx(0.25)
    assert model.n_communities == 2


def test_geometric_not_arithmetic_mean_over_communities():
    scores = synthetic_scores()
    scores.loc[(scores.arm == "model_a") & (scores.community_id == 2), "mae"] = 16.0
    result = secondary_metrics.geometric_mean_relative(scores, "mae")
    assert result[result.arm == "model_a"].avg_rel_mae.iloc[0] == pytest.approx(np.sqrt(0.5 * 2.0))


def test_reference_is_matched_per_cell_not_across_tiers():
    scores = synthetic_scores()
    other_tier = scores[scores.arm == "model_a"].assign(tier="analysis")
    result = secondary_metrics.geometric_mean_relative(pd.concat([scores, other_tier]), "rmse")
    assert set(result[result.arm == "model_a"].tier) == {"aifs"}


def test_zero_reference_is_dropped_not_divided():
    scores = synthetic_scores()
    scores.loc[(scores.arm == "seasonal_naive_168") & (scores.community_id == 2), "rmse"] = 0.0
    result = secondary_metrics.geometric_mean_relative(scores, "rmse")
    assert result[result.arm == "model_a"].n_communities.iloc[0] == 1


def test_median_r2_over_communities():
    result = secondary_metrics.median_over_communities(synthetic_scores(), "r2")
    assert result[result.arm == "model_a"].r2_median.iloc[0] == pytest.approx(0.85)


def test_seed_spread_only_for_multi_seed_models():
    per_seed, spread = secondary_metrics.seed_spread(synthetic_scores(with_seeds=True), "mae")
    assert set(spread.arm) == {"model_a"}
    assert spread.n_seeds.iloc[0] == 2
    assert spread.minimum.iloc[0] == pytest.approx(0.5)
    assert spread.maximum.iloc[0] == pytest.approx(0.75)
    assert spread.range.iloc[0] == pytest.approx(0.25)
    assert sorted(per_seed.seed) == [1, 2]


def test_entrypoint_writes_tables_and_refuses_non_empty_dir(tmp_path):
    for target in build_secondary_metrics.TARGETS:
        directory = tmp_path / "scores" / target / "common_origins"
        directory.mkdir(parents=True)
        scores = synthetic_scores(with_seeds=True).assign(target=target)
        scores.to_parquet(directory / "scores.parquet")
        scores[scores.seed == 1].drop(columns="seed").to_parquet(directory / "scores_seed_mean.parquet")
    out_dir = tmp_path / "out"
    assert build_secondary_metrics.main(["--scores_dir", str(tmp_path / "scores"), "--output_dir", str(out_dir)]) == 0
    table = pd.read_csv(out_dir / "secondary_metrics.csv")
    assert set(table.target) == {"consumption", "generation"}
    assert table[table.arm == "model_a"].avg_rel_rmse.tolist() == pytest.approx([0.25, 0.25])
    assert (out_dir / "provenance.json").exists()
    assert build_secondary_metrics.main(["--scores_dir", str(tmp_path / "scores"), "--output_dir", str(out_dir)]) == 2


def normalised_table():
    return pd.DataFrame({"community_code": ["S01", "S02", "S03"], "model_a": [10.0, 30.0, 20.0],
                         "seasonal_naive_168": [40.0, 50.0, 60.0], "mean_truth": [5.0, 50.0, 12.0]})


def test_median_normalised_mae_per_arm_skips_code_and_mean_level():
    result = secondary_metrics.median_normalised_mae(normalised_table(), "consumption", "aifs", "24-72h")
    assert sorted(result.arm) == ["model_a", "seasonal_naive_168"]
    model = result[result.arm == "model_a"].iloc[0]
    assert model.nmae_percent_median == pytest.approx(20.0)
    assert (model.n_communities, model.mean_truth_min, model.mean_truth_max) == (3, 5.0, 50.0)


def test_entrypoint_writes_nmae_median_with_normalised_dir(tmp_path):
    for target in build_secondary_metrics.TARGETS:
        directory = tmp_path / "scores" / target / "common_origins"
        directory.mkdir(parents=True)
        scores = synthetic_scores(with_seeds=True).assign(target=target)
        scores.to_parquet(directory / "scores.parquet")
        scores[scores.seed == 1].drop(columns="seed").to_parquet(directory / "scores_seed_mean.parquet")
        for tier in ("aifs", "analysis"):
            normalised_table().to_csv(tmp_path / f"normalised_mae_{target}_{tier}.csv", index=False)
    out_dir = tmp_path / "out"
    assert build_secondary_metrics.main(["--scores_dir", str(tmp_path / "scores"), "--output_dir", str(out_dir),
                                         "--normalised_dir", str(tmp_path)]) == 0
    medians = pd.read_csv(out_dir / "nmae_median.csv")
    assert len(medians) == 2 * 2 * 2
    assert set(medians.lead_day) == {"24-72h"}
    assert medians[medians.arm == "model_a"].nmae_percent_median.tolist() == pytest.approx([20.0] * 4)
