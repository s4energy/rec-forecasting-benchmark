"""evaluate_benchmark.py on small synthetic grids: community selection, common start, agreement with
score_benchmark.py, breakdowns and provenance."""

import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from rec_forecasting_benchmark.benchmark.scoring import evaluation_io
from scripts.evaluation import evaluate_benchmark, score_benchmark

GRID_HASH = "gridhash0000test"
ARMS = ["xgboost", "armb", "seasonal_naive_168"]
WEATHER_FREE_ARM = "seasonal_naive_168"
TIERS = ["analysis", "aifs"]
TARGETS = ["consumption", "generation"]
COMPLETE_COMMUNITIES = [1, 2, 3, 4]
INCOMPLETE_COMMUNITY = 5
SELECTED = [1, 2, 3]
BLOCKS = {1: 0, 2: 1, 3: 2, 4: 2, 5: 2}
N_DAYS = 28
BASE_ORIGIN = pd.Timestamp("2025-06-01", tz="Europe/Vienna").tz_convert("UTC")
LATE_START_COMMUNITY = 3
LATE_START_DAYS = 5
ARM_SCALE = {"xgboost": 1.0, "armb": 0.9, "seasonal_naive_168": 1.3}
TIER_SCALE = {"analysis": 1.0, "aifs": 1.2}


def cell_frame(community_id, target, arm, tier, first_day):
    rng = np.random.default_rng([community_id, len(target), len(arm), len(tier)])
    rows = []
    for day in range(first_day, N_DAYS):
        origin = BASE_ORIGIN + pd.Timedelta(days=day)
        truth = 20.0 + 3.0 * np.sin((np.arange(72) + 7 * community_id) / 5.0)
        error = rng.normal(0.4, 1.0, 72) * ARM_SCALE[arm] * TIER_SCALE[tier]
        rows.append(pd.DataFrame(dict(
            origin=origin, time=pd.date_range(origin, periods=72, freq="h"), lead_hour=np.arange(72, dtype="int16"),
            arm=arm, tier=tier, window="26w", normalisation="raw", seed=np.int16(1),
            community_id=np.int32(community_id),
            target=target, prediction=truth + error, truth=truth, failed=False)))
    return pd.concat(rows, ignore_index=True)


def build_grid(root: pathlib.Path) -> pathlib.Path:
    grid_dir = root / "predictions" / GRID_HASH
    grid_dir.mkdir(parents=True)
    index = []
    for community_id in COMPLETE_COMMUNITIES + [INCOMPLETE_COMMUNITY]:
        first_day = LATE_START_DAYS if community_id == LATE_START_COMMUNITY else 0
        for target in TARGETS:
            for arm in ARMS:
                for tier in TIERS:
                    cell_id = f"community{community_id}_{target}_{arm}_{tier}_26w_raw_seed1"
                    base = dict(community_id=community_id, target=target, arm=arm, tier=tier, window="26w", seed=1,
                                normalisation="raw", cell_id=cell_id, spec_hash="x",
                                path=f"{GRID_HASH}/{cell_id}.parquet")
                    if arm == WEATHER_FREE_ARM and tier == "aifs":
                        index.append(dict(base, status="alias", alias_of=cell_id.replace("_aifs_", "_analysis_")))
                        continue
                    if (community_id == INCOMPLETE_COMMUNITY and target == "generation" and arm == "armb"
                            and tier == "aifs"):
                        continue
                    cell_frame(community_id, target, arm, tier, first_day).to_parquet(grid_dir / f"{cell_id}.parquet")
                    index.append(dict(base, status="run", alias_of=""))
    pd.DataFrame(index).to_csv(grid_dir / "cell_index.csv", index=False)
    return grid_dir


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("evaluate_benchmark")
    grid_dir = build_grid(root)
    pd.DataFrame([dict(community_id=community_id, weather_block=block, generation_stratum="pv" if community_id % 2
                       else "mixed")
                  for community_id, block in BLOCKS.items()]).to_csv(root / "admitted.csv", index=False)
    pd.DataFrame([dict(community_id=community_id, generation_stratum="pv" if community_id % 2 else "mixed")
                  for community_id in BLOCKS]).to_csv(root / "strata.csv", index=False)
    pd.DataFrame([dict(community_id=community_id, target=target, denominator=1.5, in_sample_mean=20.0,
                       passes_floor=True)
                  for community_id in BLOCKS for target in TARGETS]).to_csv(root / "denominators.csv", index=False)
    return root, grid_dir


def evaluate(workspace, out_name, communities=SELECTED, common_start="none", extra=()):
    root, grid_dir = workspace
    out_dir = root / out_name
    code = evaluate_benchmark.main([
        "--predictions_dir", str(grid_dir), "--admitted_csv", str(root / "admitted.csv"),
        "--generation_strata_csv", str(root / "strata.csv"), "--denominators_csv", str(root / "denominators.csv"),
        "--output_dir", str(out_dir), "--roster_window", "26w", "--arms", *ARMS, "--tiers", *TIERS,
        "--communities", ",".join(str(community) for community in communities), "--common_start", common_start,
        "--n_resamples", "300", "--control_arm", "xgboost", *extra])
    return code, out_dir


@pytest.fixture(scope="module")
def full_run(workspace):
    code, out_dir = evaluate(workspace, "full")
    assert code == 0
    return out_dir


def test_only_the_selected_communities_are_read(full_run):
    scores = pd.read_parquet(full_run / "scores_seed_mean.parquet")
    assert set(scores.community_id) == set(SELECTED)
    provenance = json.loads((full_run / "evaluation_provenance.json").read_text())
    assert provenance["n_cells_read"] == len(SELECTED) * len(TARGETS) * len(ARMS) * len(TIERS)
    assert provenance["communities"] == SELECTED


def test_an_incomplete_community_is_refused_and_named(workspace, caplog):
    with caplog.at_level("ERROR"):
        code, out_dir = evaluate(workspace, "incomplete", communities=[1, INCOMPLETE_COMMUNITY])
    assert code != 0
    assert f"community {INCOMPLETE_COMMUNITY}" in caplog.text
    assert not (out_dir / "weather_cost.csv").exists()


def test_an_unknown_community_is_refused_and_named(workspace, caplog):
    with caplog.at_level("ERROR"):
        code, _ = evaluate(workspace, "unknown", communities=[1, 999])
    assert code != 0
    assert "999" in caplog.text


def test_select_community_cells_rejects_a_missing_table(workspace):
    _, grid_dir = workspace
    index = pd.read_csv(grid_dir / "cell_index.csv")
    index.loc[index.community_id.eq(1) & index.status.eq("run"), "path"] = "nowhere/missing.parquet"
    with pytest.raises(evaluation_io.CommunityCoverageError, match="community 1"):
        evaluation_io.select_community_cells(index, [1], ARMS, TIERS, "26w", "raw", grid_dir)


def test_auto_common_start_removes_exactly_the_early_origins(workspace, full_run):
    code, out_dir = evaluate(workspace, "auto", common_start="auto")
    assert code == 0
    provenance = json.loads((out_dir / "evaluation_provenance.json").read_text())
    expected_start = BASE_ORIGIN + pd.Timedelta(days=LATE_START_DAYS)
    assert pd.Timestamp(provenance["common_start"]) == expected_start
    full = pd.read_parquet(full_run / "scores.parquet")
    common = pd.read_parquet(out_dir / "scores.parquet")
    assert set(full[full.lead_day == "1"].n_origins) == {N_DAYS, N_DAYS - LATE_START_DAYS}
    assert set(common[common.lead_day == "1"].n_origins) == {N_DAYS - LATE_START_DAYS}


def test_a_date_common_start_is_midnight_in_vienna(workspace):
    code, out_dir = evaluate(workspace, "dated", common_start="2025-06-10")
    assert code == 0
    provenance = json.loads((out_dir / "evaluation_provenance.json").read_text())
    assert pd.Timestamp(provenance["common_start"]) == pd.Timestamp("2025-06-09T22:00:00Z")
    scores = pd.read_parquet(out_dir / "scores.parquet")
    assert set(scores[scores.lead_day == "1"].n_origins) == {N_DAYS - 9}


@pytest.mark.parametrize("name,keys", [("weather_cost.csv", ["target", "arm", "lead_day"]),
                                       ("roster.csv", ["target", "arm"]),
                                       ("lead_day_profile.csv", ["target", "arm", "tier", "contrast"])])
def test_point_estimates_equal_those_of_score_benchmark(workspace, full_run, name, keys):
    root, grid_dir = workspace
    subset_root = root / "subset_root"
    subset_dir = subset_root / "subset_grid"
    subset_dir.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(grid_dir / "cell_index.csv")
    index = index[index.community_id.isin(SELECTED)].assign(path=lambda frame: [str(root / "predictions" / path)
                                                                        for path in frame.path])
    index.to_csv(subset_dir / "cell_index.csv", index=False)
    reference_dir = root / "reference"
    code = score_benchmark.main([
        "--predictions_dir", str(subset_root), "--admitted_csv", str(root / "admitted.csv"),
        "--denominators_csv", str(root / "denominators.csv"), "--output_dir", str(reference_dir),
        "--roster_window", "26w", "--arms", *ARMS, "--tiers", *TIERS, "--control_arm", "xgboost"])
    assert code == 0
    reference = pd.read_csv(reference_dir / name)
    produced = pd.read_csv(full_run / name)
    if "not_applicable" in reference:
        reference = reference[~reference.not_applicable.astype(bool)]
        produced = produced[~produced.not_applicable.astype(bool)]
    merged = reference.merge(produced, on=keys, suffixes=("_ref", ""))
    assert len(merged) == len(reference) > 0
    for column in ("ratio", "n_same_sign", "mean_log_ratio", "ci_low_block_percentile"):
        reference_column = "ci_low_ref" if column == "ci_low_block_percentile" else f"{column}_ref"
        assert np.allclose(merged[column], merged[reference_column], equal_nan=True, rtol=0, atol=1e-12)


def test_every_estimate_row_carries_four_intervals_and_two_way_is_primary(full_run):
    for name in ("weather_cost.csv", "roster.csv", "lead_day_profile.csv"):
        table = pd.read_csv(full_run / name)
        if "not_applicable" in table:
            table = table[~table.not_applicable.astype(bool)]
        for method in ("block_percentile", "t", "bca", "two_way"):
            assert f"ci_low_{method}" in table and f"ci_high_{method}" in table
        assert set(table.interval_primary) == {"two_way"}
        assert np.allclose(table.ci_low, table.ci_low_two_way, equal_nan=True)
        assert np.allclose(table.ci_high, table.ci_high_two_way, equal_nan=True)
        assert table.ci_low_two_way.notna().all()
        assert (table.ci_low_two_way <= table.ci_high_two_way).all()


def test_the_weather_free_arm_has_no_weather_cost_interval(full_run):
    table = pd.read_csv(full_run / "weather_cost.csv")
    naive = table[table.arm == WEATHER_FREE_ARM]
    assert naive.not_applicable.all()
    assert naive.ci_low_two_way.isna().all()


def test_breakdown_files_and_provenance_are_written(full_run):
    expected = {"per_community_weather_cost.csv": ["mae_aifs", "mae_analysis", "ratio"],
                "per_community_roster.csv": ["mae", "control_mae", "ratio"],
                "roster_by_tier_and_lead.csv": ["geomean_ratio", "median_ratio", "min_ratio", "max_ratio"],
                "weather_cost_by_stratum.csv": ["generation_stratum", "geomean_ratio"],
                "roster_by_stratum.csv": ["generation_stratum", "geomean_ratio"],
                "seasonal.csv": ["contrast", "season", "n_hours"],
                "metric_agreement.csv": ["rank_mase", "rank_nrmse", "rank_abs_bias"],
                "bias_by_month.csv": ["month", "median_bias_over_mae", "median_bias_over_mean_truth"]}
    for name, columns in expected.items():
        table = pd.read_csv(full_run / "breakdown" / name)
        assert len(table) > 0, name
        assert set(columns) <= set(table.columns), name
    provenance = json.loads((full_run / "evaluation_provenance.json").read_text())
    for key in ("git_commit", "git_dirty", "argv", "communities", "common_start", "n_resamples", "seed",
                "interval_methods", "predictions_dir", "n_cells_read"):
        assert key in provenance
    assert provenance["common_start"] is None and provenance["n_resamples"] == 300


def test_the_per_community_breakdown_matches_hand_computed_mae(full_run):
    roster = pd.read_csv(full_run / "breakdown" / "per_community_roster.csv")
    scores = pd.read_parquet(full_run / "scores_seed_mean.parquet")
    row = roster[(roster.community_id == 1) & (roster.target == "consumption") & (roster.arm == "armb")
                 & (roster.tier == "aifs") & (roster.lead_day == "24-72h")].iloc[0]
    own = scores[(scores.community_id == 1) & (scores.target == "consumption") & (scores.tier == "aifs")
                 & (scores.lead_day == "24-72h")].set_index("arm")
    assert row.mae == pytest.approx(own.loc["armb", "mae"])
    assert row.ratio == pytest.approx(own.loc["armb", "mae"] / own.loc["xgboost", "mae"])


def test_seasonal_split_covers_the_summer_months_of_the_sample(full_run):
    seasonal = pd.read_csv(full_run / "breakdown" / "seasonal.csv")
    assert set(seasonal.season) == {"JJA"}
    assert set(seasonal.contrast) == {"weather_cost_aifs_vs_analysis", "roster_vs_control_aifs"}


def test_a_method_subset_without_two_way_makes_the_first_method_primary(workspace):
    code, out_dir = evaluate(workspace, "subset_methods", extra=("--interval_methods", "t", "block_percentile"))
    assert code == 0
    table = pd.read_csv(out_dir / "roster.csv")
    assert set(table.interval_primary) == {"t"}
    assert "ci_low_two_way" not in table
