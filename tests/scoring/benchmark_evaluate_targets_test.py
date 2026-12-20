"""The --targets flag of evaluate_benchmark.py: single-target selection, unchanged default, provenance and
comparability of runs."""

import json

import pandas as pd
import pytest
from benchmark_evaluate_test import ARMS, BLOCKS, SELECTED, TARGETS, TIERS, build_grid
from rec_forecasting_benchmark.benchmark.scoring import evaluation_comparison, evaluation_io
from scripts.evaluation import evaluate_benchmark

CONSUMPTION_ONLY = ["consumption"]


@pytest.fixture(scope="module")
def consumption_only_workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("evaluate_benchmark_targets")
    grid_dir = build_grid(root)
    index = pd.read_csv(grid_dir / "cell_index.csv")
    index[index.target == "consumption"].to_csv(grid_dir / "cell_index.csv", index=False)
    pd.DataFrame([dict(community_id=community_id, weather_block=block, generation_stratum="pv" if community_id % 2
                       else "mixed")
                  for community_id, block in BLOCKS.items()]).to_csv(root / "admitted.csv", index=False)
    pd.DataFrame([dict(community_id=community_id, generation_stratum="pv" if community_id % 2 else "mixed")
                  for community_id in BLOCKS]).to_csv(root / "strata.csv", index=False)
    pd.DataFrame([dict(community_id=community_id, target="consumption", denominator=1.5, in_sample_mean=20.0,
                       passes_floor=True) for community_id in BLOCKS]).to_csv(root / "denominators.csv", index=False)
    return root, grid_dir


@pytest.fixture(scope="module")
def complete_index(tmp_path_factory):
    grid_dir = build_grid(tmp_path_factory.mktemp("complete_grid"))
    return pd.read_csv(grid_dir / "cell_index.csv"), grid_dir


def select(index, grid_dir, **extra):
    return evaluation_io.select_community_cells(index, SELECTED, ARMS, TIERS, "26w", "raw", grid_dir, **extra)


def test_a_consumption_only_community_is_accepted_with_targets_and_refused_without(complete_index):
    index, grid_dir = complete_index
    consumption_only = index[index.target == "consumption"]
    selected = select(consumption_only, grid_dir, targets=CONSUMPTION_ONLY)
    assert len(selected) > 0 and set(selected.target) == set(CONSUMPTION_ONLY)
    with pytest.raises(evaluation_io.CommunityCoverageError, match="generation"):
        select(consumption_only, grid_dir)


def test_targets_restrict_the_rows_of_a_complete_index(complete_index):
    index, grid_dir = complete_index
    assert set(select(index, grid_dir, targets=CONSUMPTION_ONLY).target) == set(CONSUMPTION_ONLY)


def test_the_default_equals_both_targets_explicitly(complete_index):
    index, grid_dir = complete_index
    default = select(index, grid_dir)
    explicit = select(index, grid_dir, targets=TARGETS)
    assert set(default.target) == set(TARGETS)
    pd.testing.assert_frame_equal(default, explicit)


def test_main_with_targets_writes_only_that_target_and_records_it(consumption_only_workspace):
    root, grid_dir = consumption_only_workspace
    out_dir = root / "out"
    code = evaluate_benchmark.main([
        "--predictions_dir", str(grid_dir), "--admitted_csv", str(root / "admitted.csv"),
        "--generation_strata_csv", str(root / "strata.csv"), "--denominators_csv", str(root / "denominators.csv"),
        "--output_dir", str(out_dir), "--roster_window", "26w", "--arms", *ARMS, "--tiers", *TIERS,
        "--targets", "consumption", "--communities", ",".join(str(community) for community in SELECTED),
        "--common_start", "none", "--n_resamples", "300", "--control_arm", "xgboost"])
    assert code == 0
    roster = pd.read_csv(out_dir / "roster.csv")
    assert len(roster) > 0 and set(roster.target) == set(CONSUMPTION_ONLY)
    provenance = json.loads((out_dir / "evaluation_provenance.json").read_text())
    assert provenance["targets"] == CONSUMPTION_ONLY


def test_runs_with_and_without_targets_in_the_sidecar_compare_as_both_targets():
    reference = dict(arms=ARMS, tiers=TIERS)
    evaluation_comparison.check_comparable(reference, dict(reference, targets=TARGETS))
    with pytest.raises(evaluation_comparison.IncomparableRunsError, match="targets"):
        evaluation_comparison.check_comparable(reference, dict(reference, targets=CONSUMPTION_ONLY))
