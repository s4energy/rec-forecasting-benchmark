"""The net seed-spread family file: descriptive copies of the `tuning_ladder_nets` contrasts
of tuning_families.yaml for seeds 2, 3 and 1-3."""
import pathlib

from rec_forecasting_benchmark.benchmark.scoring import family_evaluation

CONFIG = pathlib.Path(__file__).resolve().parents[2] / "config" / "journal_benchmark" / "families"


def test_the_spread_families_mirror_the_tuning_net_contrasts_without_band_or_outcome():
    spread, _ = family_evaluation.load_families(CONFIG / "nets_seed_spread_families.yaml")
    tuning, _ = family_evaluation.load_families(CONFIG / "tuning_families.yaml")
    reference = tuning["tuning_ladder_nets"]
    assert list(spread) == ["tuning_ladder_nets_seed2", "tuning_ladder_nets_seed3", "tuning_ladder_nets_seeds123"]
    for name, seeds in zip(spread, ((2,), (3,), (1, 2, 3))):
        family = spread[name]
        assert {(c.name, c.a, c.b) for c in family.contrasts} == {(c.name, c.a, c.b) for c in reference.contrasts}
        assert {c.role for c in family.contrasts} == {"descriptive"}
        assert {(s.arm, s.tier, s.window) for s in family.selectors.values()} == {
            (s.arm, s.tier, s.window) for s in reference.selectors.values()}
        assert {s.seeds for s in family.selectors.values()} == {seeds}
