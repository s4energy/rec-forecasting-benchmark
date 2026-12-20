"""The sensitivity family file: every cell of grid_sensitivity_aifs18.yaml and grid_sensitivity_refit_covariates.yaml
is side a of exactly one descriptive contrast against its roster arm on the same tier, target and seed."""
import pathlib

import yaml

from rec_forecasting_benchmark.benchmark.scoring import family_evaluation

CONFIG = pathlib.Path(__file__).resolve().parents[2] / "config" / "journal_benchmark"
ROSTER_ARM = {"catboost_every7": "catboost", "catboost_every30": "catboost", "lstm_every7": "lstm",
              "lstm_every30": "lstm", "chronos2_gradonly": "chronos2", "tirex2_gradonly": "tirex2",
              "timestral_209m_gradonly": "timestral_209m", "catboost_withtemp": "catboost", "lstm_withtemp": "lstm"}


def _grid_cells(grid_name: str, source: str) -> set[tuple]:
    grid = yaml.safe_load((CONFIG / "grids" / grid_name).read_text())
    cells = set()
    for arm, spec in grid["arms"].items():
        for target in spec.get("targets", grid["targets"]):
            for tier in spec.get("tiers", grid["tiers"]):
                cells.add((arm, tier, target, source))
    return cells


def test_every_sensitivity_cell_is_paired_once_with_its_roster_arm_on_the_same_tier_and_seed():
    families, meta = family_evaluation.load_families(CONFIG / "families" / "sensitivity_families.yaml")
    assert set(meta["sources"]) == {"main", "aifs18"}
    expected = (_grid_cells("grid_sensitivity_aifs18.yaml", "aifs18")
                | _grid_cells("grid_sensitivity_refit_covariates.yaml", "main"))
    paired = []
    for family in families.values():
        assert family.require_same_device
        assert family.outcome is None and family.outcomes is None and family.band is None
        for contrast in family.contrasts:
            assert contrast.role == "descriptive"
            side_a, side_b = family.selectors[contrast.a], family.selectors[contrast.b]
            assert side_b.source == "main" and side_b.arm == ROSTER_ARM.get(side_a.arm, side_a.arm)
            assert side_a.seeds == side_b.seeds == (1,)
            assert (side_a.window, side_a.normalisation) == (side_b.window, side_b.normalisation) == ("26w", "raw")
            if side_a.source == "aifs18":
                assert (side_a.tier, side_b.tier) == ("aifs18", "aifs")
            else:
                assert side_a.tier == side_b.tier
            for target in family.targets:
                paired.append((side_a.arm, side_a.tier, target, side_a.source))
    assert sorted(paired) == sorted(expected)
