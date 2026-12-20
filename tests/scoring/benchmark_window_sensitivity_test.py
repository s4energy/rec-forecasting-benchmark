"""Window sensitivity (`evaluate_benchmark.py --compare_to`, `evaluation_comparison.py`) on the synthetic
grid of `benchmark_evaluate_test.py`: the comparison reproduces both runs' estimates, counts the
origins the window removed, and refuses runs that differ in more than their common start."""

import numpy as np
import pandas as pd
import pytest
from rec_forecasting_benchmark.benchmark.scoring import evaluation_comparison
from benchmark_evaluate_test import (COMPLETE_COMMUNITIES, LATE_START_DAYS, N_DAYS, SELECTED,  # noqa: F401
                                     evaluate, full_run, workspace)  # noqa: F401

ESTIMATE_FILES = {"weather_cost": ["target", "arm", "lead_day"], "roster": ["target", "arm", "tier", "lead_day"],
                  "lead_day_profile": ["target", "arm", "tier", "contrast"]}


@pytest.fixture(scope="module")
def compared_run(workspace, full_run):
    code, out_dir = evaluate(workspace, "auto_compared", common_start="auto", extra=("--compare_to", str(full_run)))
    assert code == 0
    return out_dir


@pytest.mark.parametrize("name", list(ESTIMATE_FILES))
def test_the_comparison_carries_both_runs_estimates_unchanged(full_run, compared_run, name):
    keys = ESTIMATE_FILES[name]
    comparison = pd.read_csv(compared_run / "window_sensitivity" / f"window_sensitivity_{name}.csv")
    for side, run_dir in (("reference", full_run), ("variant", compared_run)):
        expected = pd.read_csv(run_dir / f"{name}.csv")[keys + ["ratio"]]
        merged = expected.merge(comparison[keys + [f"ratio_{side}"]], on=keys, how="left")
        np.testing.assert_array_equal(merged.ratio.to_numpy(), merged[f"ratio_{side}"].to_numpy())
    applicable = comparison.dropna(subset=["ratio_reference", "ratio_variant"])
    np.testing.assert_allclose(applicable.relative_change, applicable.ratio_variant / applicable.ratio_reference - 1)


def test_the_sample_table_counts_the_origins_the_window_removed(compared_run):
    samples = pd.read_csv(compared_run / "window_sensitivity" / "window_sensitivity_samples.csv")
    intersection = samples[samples.level == "intersection"].set_index("target")
    assert set(intersection.removed_by_window) == {LATE_START_DAYS * (len(SELECTED) - 1)}
    assert set(intersection.kept_keys_reference) == {N_DAYS * len(SELECTED) - LATE_START_DAYS}


def test_a_run_compared_with_an_identical_run_changes_nothing(workspace, full_run):
    code, out_dir = evaluate(workspace, "full_again", extra=("--compare_to", str(full_run)))
    assert code == 0
    summary = pd.read_csv(out_dir / "window_sensitivity" / "window_sensitivity_summary.csv")
    assert summary.max_abs_relative_change.fillna(0).max() == 0
    assert summary.n_only_one_run.sum() == 0
    assert summary.loc[summary.table == "roster", "n_rank_changes"].item() == 0


def test_runs_over_other_communities_are_refused_before_any_work(workspace, full_run):
    with pytest.raises(evaluation_comparison.IncomparableRunsError, match="communities"):
        evaluate(workspace, "other_communities", communities=COMPLETE_COMMUNITIES,
                 extra=("--compare_to", str(full_run)))
    root, _ = workspace
    assert not (root / "other_communities").exists()


def test_a_reference_that_is_no_evaluation_is_refused(workspace, tmp_path):
    with pytest.raises(FileNotFoundError, match="evaluation_provenance.json"):
        evaluate(workspace, "no_reference", extra=("--compare_to", str(tmp_path)))


def test_a_row_of_only_one_run_or_without_a_ratio_stays_with_a_nan_change():
    keys = ["target", "arm"]
    reference = pd.DataFrame(dict(target=["c", "c", "c"], arm=["a", "b", "naive"], ratio=[0.8, 1.1, np.nan]))
    variant = pd.DataFrame(dict(target=["c", "c", "c"], arm=["a", "naive", "new"], ratio=[0.9, np.nan, 1.0]))
    table = evaluation_comparison.compare_estimates(reference, variant, keys).set_index("arm")
    assert table.loc["a", "relative_change"] == pytest.approx(0.125)
    assert table.loc["b", "present_in"] == "reference" and np.isnan(table.loc["b", "relative_change"])
    assert table.loc["new", "present_in"] == "variant" and np.isnan(table.loc["new", "relative_change"])
    assert table.loc["naive", "present_in"] == "both" and np.isnan(table.loc["naive", "relative_change"])


def test_two_arms_swapping_places_count_as_two_rank_changes():
    keys = ESTIMATE_FILES["roster"]
    base = dict(target="consumption", tier="aifs", lead_day="24-72h")
    reference = pd.DataFrame([dict(base, arm="a", ratio=0.80), dict(base, arm="b", ratio=0.85),
                              dict(base, arm="c", ratio=1.20)])
    variant = reference.assign(ratio=[0.86, 0.85, 1.21])
    table = evaluation_comparison.add_roster_ranks(evaluation_comparison.compare_estimates(reference, variant, keys))
    assert table.set_index("arm").rank_changed.to_dict() == {"a": True, "b": True, "c": False}
