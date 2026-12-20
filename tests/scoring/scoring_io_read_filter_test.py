"""`scoring_io.read_predictions` with `arms`/`tiers` loads only those cells, keeps the run cells that alias rows
copy, and returns the same tables for the selected arms as a read of the whole grid."""

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import scoring_io


def write_grid(grid_dir):
    grid_dir.mkdir(parents=True)
    rows = []
    for arm in ("seasonal_naive_168", "xgboost", "ridge"):
        for tier in ("analysis", "aifs"):
            cell_id = f"community1_{arm}_{tier}"
            if arm == "seasonal_naive_168" and tier == "aifs":
                rows.append(dict(cell_id=cell_id, status="alias", alias_of="community1_seasonal_naive_168_analysis",
                                 path="", arm=arm, tier=tier))
                continue
            frame = pd.DataFrame(dict(community_id=1, arm=arm, tier=tier, target="consumption",
                                      prediction=[1.0, 2.0], truth=[1.5, 2.5]))
            frame.to_parquet(grid_dir / f"{cell_id}.parquet", index=False)
            rows.append(dict(cell_id=cell_id, status="run", alias_of="", path=f"{cell_id}.parquet", arm=arm, tier=tier))
    pd.DataFrame(rows).to_csv(grid_dir / scoring_io.CELL_INDEX_FILE, index=False)


def cells(frames):
    return sorted((frame.arm.iloc[0], frame.tier.iloc[0], bool(frame[scoring_io.scoring.ALIAS_COLUMN].iloc[0]))
                  for frame in frames)


def test_arm_filter_reads_only_the_selected_arms_and_keeps_alias_sources(tmp_path):
    grid_dir = tmp_path / "predictions" / "abc"
    write_grid(grid_dir)
    selected = scoring_io.read_predictions(grid_dir, arms=["seasonal_naive_168", "xgboost"],
                                           tiers=["analysis", "aifs"])
    assert cells(selected) == [("seasonal_naive_168", "aifs", True), ("seasonal_naive_168", "analysis", False),
                               ("xgboost", "aifs", False), ("xgboost", "analysis", False)]
    everything = scoring_io.read_predictions(grid_dir)
    assert len(everything) == 6
    subset = [frame for frame in everything if frame.arm.iloc[0] != "ridge"]
    assert cells(subset) == cells(selected)


def test_tier_filter_keeps_the_analysis_cell_an_alias_copies(tmp_path):
    grid_dir = tmp_path / "predictions" / "abc"
    write_grid(grid_dir)
    index = pd.read_csv(grid_dir / scoring_io.CELL_INDEX_FILE, keep_default_na=False)
    rows = scoring_io.select_index_rows(index, arms=["seasonal_naive_168"], tiers=["aifs"])
    assert sorted(rows.cell_id) == ["community1_seasonal_naive_168_aifs", "community1_seasonal_naive_168_analysis"]
