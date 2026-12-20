"""--roster_tiers and --lead_day_profile_arms of evaluate_benchmark.py: defaults (forecast tier, control only), rows
of both tiers equal the single-tier rows, more profile arms, provenance and comparability with sidecars that lack the
two settings."""

import json

import pandas as pd
import pytest
from benchmark_evaluate_test import ARMS, SELECTED, TIERS, evaluate, workspace  # noqa: F401  (fixture)
from rec_forecasting_benchmark.benchmark.scoring import evaluation_comparison
from scripts.evaluation import evaluate_benchmark

CONTROL = "xgboost"
PROFILE_ARMS = ["xgboost", "armb"]


@pytest.fixture(scope="module")
def default_run(workspace):  # noqa: F811
    code, out_dir = evaluate(workspace, "tiers_default")
    assert code == 0
    return out_dir


@pytest.fixture(scope="module")
def explicit_default_run(workspace):  # noqa: F811
    code, out_dir = evaluate(workspace, "tiers_explicit_default",
                             extra=["--roster_tiers", "aifs", "--lead_day_profile_arms", CONTROL])
    assert code == 0
    return out_dir


@pytest.fixture(scope="module")
def both_run(workspace):  # noqa: F811
    code, out_dir = evaluate(workspace, "tiers_both",
                             extra=["--roster_tiers", "analysis,aifs", "--lead_day_profile_arms", *PROFILE_ARMS])
    assert code == 0
    return out_dir


def test_the_default_has_forecast_tier_roster_rows_and_control_profile_rows_only(default_run):
    roster = pd.read_csv(default_run / "roster.csv")
    profile = pd.read_csv(default_run / "lead_day_profile.csv")
    assert set(roster.tier) == {"aifs"}
    assert set(profile.arm) == {CONTROL}


def test_stating_the_defaults_changes_no_output_file(default_run, explicit_default_run):
    for name in ("roster.csv", "lead_day_profile.csv", "weather_cost.csv", "community_geomean.csv",
                 "common_sample_log.csv"):
        assert (default_run / name).read_bytes() == (explicit_default_run / name).read_bytes(), name


def test_both_tier_roster_forecast_rows_equal_the_single_tier_roster(default_run, both_run):
    single = pd.read_csv(default_run / "roster.csv")
    both = pd.read_csv(both_run / "roster.csv")
    assert set(both.tier) == {"analysis", "aifs"}
    forecast = both[both.tier == "aifs"].reset_index(drop=True)
    pd.testing.assert_frame_equal(forecast, single)


def test_the_analysis_roster_rows_carry_intervals_and_counts(both_run):
    analysis = pd.read_csv(both_run / "roster.csv").query("tier == 'analysis'")
    assert len(analysis) > 0
    assert analysis[["ratio", "ci_low", "ci_high", "n_same_sign", "n_communities"]].notna().all().all()
    assert (analysis.ci_low <= analysis.ratio).all() and (analysis.ratio <= analysis.ci_high).all()
    assert (analysis.n_communities == len(SELECTED)).all()


def test_profile_arms_give_rows_per_arm_and_the_control_rows_are_unchanged(default_run, both_run):
    single = pd.read_csv(default_run / "lead_day_profile.csv")
    both = pd.read_csv(both_run / "lead_day_profile.csv")
    assert set(both.arm) == set(PROFILE_ARMS)
    assert both[["ci_low", "ci_high"]].notna().all().all()
    control_rows = both[both.arm == CONTROL].reset_index(drop=True)
    pd.testing.assert_frame_equal(control_rows, single)


def test_provenance_records_both_options(default_run, both_run):
    default = json.loads((default_run / "evaluation_provenance.json").read_text())
    both = json.loads((both_run / "evaluation_provenance.json").read_text())
    assert default["roster_tiers"] == ["aifs"] and default["lead_day_profile_arms"] == [CONTROL]
    assert both["roster_tiers"] == ["analysis", "aifs"] and both["lead_day_profile_arms"] == PROFILE_ARMS


def test_a_roster_tier_outside_tiers_and_a_profile_arm_outside_arms_are_refused(workspace):  # noqa: F811
    with pytest.raises(ValueError, match="roster_tiers"):
        evaluate(workspace, "tiers_bad_tier", extra=["--roster_tiers", "nwp"])
    with pytest.raises(ValueError, match="lead_day_profile_arms"):
        evaluate(workspace, "tiers_bad_arm", extra=["--lead_day_profile_arms", "ghost"])


def test_sidecars_without_the_two_settings_compare_as_forecast_tier_and_control_only():
    without_settings = dict(arms=ARMS, tiers=TIERS, control_arm=CONTROL)
    evaluation_comparison.check_comparable(
        without_settings, dict(without_settings, roster_tiers=["aifs"], lead_day_profile_arms=[CONTROL]))
    with pytest.raises(evaluation_comparison.IncomparableRunsError, match="roster_tiers"):
        evaluation_comparison.check_comparable(without_settings,
                                               dict(without_settings, roster_tiers=["analysis", "aifs"]))
    with pytest.raises(evaluation_comparison.IncomparableRunsError, match="lead_day_profile_arms"):
        evaluation_comparison.check_comparable(without_settings,
                                               dict(without_settings, lead_day_profile_arms=PROFILE_ARMS))


def test_compare_to_a_run_with_other_tiers_is_refused(workspace, default_run):  # noqa: F811
    with pytest.raises(evaluation_comparison.IncomparableRunsError, match="roster_tiers"):
        evaluate(workspace, "tiers_compare", extra=["--roster_tiers", "analysis,aifs", "--compare_to",
                                                    str(default_run)])


def test_parse_arguments_defaults():
    arguments = evaluate_benchmark.parse_arguments(
        ["--output_dir", "o", "--roster_window", "26w", "--arms", "xgboost", "--communities", "1",
         "--common_start", "none"])
    assert arguments.roster_tiers == ["aifs"] and arguments.lead_day_profile_arms is None
