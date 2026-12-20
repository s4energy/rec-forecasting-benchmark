"""The post-hoc family tuned nets vs zero-shot Chronos-2 is descriptive only and has the header of
tuning_families.yaml."""

import pathlib

import yaml
from rec_forecasting_benchmark.benchmark.scoring import family_evaluation

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config" / "journal_benchmark" / "families"
POST_HOC_FILE = CONFIG_DIR / "tuned_nets_vs_zero_shot_families.yaml"
TUNING_FAMILIES_FILE = CONFIG_DIR / "tuning_families.yaml"


def test_post_hoc_family_is_descriptive_and_without_outcomes():
    families, _ = family_evaluation.load_families(POST_HOC_FILE)
    assert list(families) == ["tuned_nets_vs_zero_shot"]
    family = families["tuned_nets_vs_zero_shot"]
    assert {contrast.role for contrast in family.contrasts} == {"descriptive"}
    assert not yaml.safe_load(POST_HOC_FILE.read_text())["families"]["tuned_nets_vs_zero_shot"].get("outcomes")


def test_post_hoc_header_matches_the_tuning_families_header():
    post_hoc = yaml.safe_load(POST_HOC_FILE.read_text())
    tuning = yaml.safe_load(TUNING_FAMILIES_FILE.read_text())
    assert post_hoc["sources"] == tuning["sources"]
    assert post_hoc["defaults"] == tuning["defaults"]
    assert post_hoc["community_sets"]["all_scored"] == tuning["community_sets"]["all_scored"]


def test_net_selectors_read_seed_one_and_chronos_is_seed_invariant():
    selectors = yaml.safe_load(POST_HOC_FILE.read_text())["families"]["tuned_nets_vs_zero_shot"]["selectors"]
    for label, selector in selectors.items():
        if selector["arm"] == "chronos2":
            assert selector["seed_invariant"] is True
        else:
            assert selector["seeds"] == [1], label
