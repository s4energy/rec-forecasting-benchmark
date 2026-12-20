"""The post-hoc family tuned models vs zero-shot Timestral 209M is descriptive only and has the header of
tuning_families.yaml."""

import pathlib

import yaml
from rec_forecasting_benchmark.benchmark.scoring import family_evaluation

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config" / "journal_benchmark" / "families"
POST_HOC_FILE = CONFIG_DIR / "tuned_vs_timestral_families.yaml"
TUNING_FAMILIES_FILE = CONFIG_DIR / "tuning_families.yaml"


def test_post_hoc_family_is_descriptive_and_without_outcomes():
    families, _ = family_evaluation.load_families(POST_HOC_FILE)
    assert list(families) == ["tuned_vs_timestral"]
    family = families["tuned_vs_timestral"]
    assert {contrast.role for contrast in family.contrasts} == {"descriptive"}
    assert not yaml.safe_load(POST_HOC_FILE.read_text())["families"]["tuned_vs_timestral"].get("outcomes")


def test_post_hoc_header_matches_the_tuning_families_header():
    post_hoc = yaml.safe_load(POST_HOC_FILE.read_text())
    tuning = yaml.safe_load(TUNING_FAMILIES_FILE.read_text())
    assert post_hoc["sources"] == tuning["sources"]
    assert post_hoc["defaults"] == tuning["defaults"]
    assert post_hoc["community_sets"]["all_scored"] == tuning["community_sets"]["all_scored"]


def test_tuned_selectors_use_published_seeds_and_foundation_models_are_seed_invariant():
    selectors = yaml.safe_load(POST_HOC_FILE.read_text())["families"]["tuned_vs_timestral"]["selectors"]
    for label, selector in selectors.items():
        if selector["arm"] in ("timestral_209m", "chronos2"):
            assert selector["seed_invariant"] is True, label
        elif selector["arm"] == "catboost_hp_transfer":
            assert selector["seeds"] == [1, 2, 3], label
        else:
            assert selector["seeds"] == [1], label


def test_every_tuned_arm_is_compared_with_timestral_in_both_tiers():
    family = yaml.safe_load(POST_HOC_FILE.read_text())["families"]["tuned_vs_timestral"]
    pairs = {(contrast["a"], contrast["b"]) for contrast in family["contrasts"]}
    for arm in ("xgboost", "catboost", "lstm", "patchtst"):
        for tier in ("aifs", "analysis"):
            assert (f"{arm}_hp_transfer@{tier}", f"timestral_209m@{tier}") in pairs
