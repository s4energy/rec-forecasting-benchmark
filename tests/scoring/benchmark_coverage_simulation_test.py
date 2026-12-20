"""The coverage simulation recovers its own parameters and is a deterministic function of its arguments."""

import numpy as np
import pandas as pd
import pytest
from rec_forecasting_benchmark.benchmark.scoring import coverage_simulation as simulation
from rec_forecasting_benchmark.benchmark.scoring import intervals

DAYS = simulation.SIMULATED_LEVEL_DAYS


def log_ratio_frame(side_a, side_b, week_positions) -> pd.DataFrame:
    error_a, error_b = side_a[0][:, 0][..., DAYS].sum(axis=-1), side_b[0][:, 0][..., DAYS].sum(axis=-1)
    community, week = np.indices(error_a.shape)
    return pd.DataFrame(dict(
        community_id=community.ravel(), week_position=np.asarray(week_positions)[week.ravel()],
        y=(np.log(error_a) - np.log(error_b)).ravel(), hours=1.0, log_sae_b=np.log(error_b).ravel()))


def components(**changes) -> simulation.VarianceComponents:
    fields = dict(mu=0.1, sd_block=0.2, sd_community=0.15, sd_week=0.25, phi=0.6, sd_residual=0.3,
                  sd_baseline_week=0.4, n_communities=0, n_weeks=0)
    fields.update(changes)
    return simulation.VarianceComponents(**fields)


def test_component_recovery_large_design():
    truth = components()
    n_blocks, per_block, n_weeks = 100, 2, 300
    block_index = np.repeat(np.arange(n_blocks), per_block)
    positions = np.arange(n_weeks)
    side_a, side_b = simulation.simulate_sides(truth, block_index, positions, np.random.default_rng(3))
    estimate = simulation.estimate_components(
        log_ratio_frame(side_a, side_b, positions), pd.Series(block_index, index=np.arange(len(block_index))))
    for name in ("sd_block", "sd_community", "sd_week", "sd_residual", "sd_baseline_week"):
        assert getattr(estimate, name) == pytest.approx(getattr(truth, name), rel=0.15), name
    assert estimate.phi == pytest.approx(truth.phi, rel=0.15)
    assert estimate.mu == pytest.approx(truth.mu, abs=0.05)
    assert (estimate.n_communities, estimate.n_weeks) == (200, 300)


def test_true_value_is_limit_of_estimator():
    truth = components(sd_block=0.05, sd_community=0.05, sd_baseline_week=0.5)
    block_index = np.repeat(np.arange(50), 2)
    positions = np.arange(5000)
    side_a, side_b = simulation.simulate_sides(truth, block_index, positions, np.random.default_rng(11))
    statistic = simulation.community_log_ratios(side_a, side_b, DAYS).mean()
    assert simulation.true_value(truth) == pytest.approx(0.1 + (0.25 ** 2 + 0.3 ** 2) / 2)
    assert statistic == pytest.approx(simulation.true_value(truth), abs=0.02)
    assert abs(statistic - truth.mu) > 0.04


def test_coverage_machinery_nominal_when_no_week_effect():
    truth = components(sd_week=0.0, phi=0.0, sd_baseline_week=0.0, n_communities=20)
    block_index = np.repeat(np.arange(10), 2)
    result = simulation.coverage_run(truth, block_index, np.arange(30), ["two_way"], n_reps=300, n_resamples=200,
                                     seed=5)
    row = result.set_index("method").loc["two_way"]
    assert 0.85 <= row.coverage <= 1.0
    assert row.n_undefined == 0
    assert row.mc_se == pytest.approx(np.sqrt(row.coverage * (1 - row.coverage) / 300))


def test_deterministic_given_seed():
    truth = components()
    block_index = np.repeat(np.arange(6), 2)
    arguments = (truth, block_index, np.arange(26), simulation.DEFAULT_METHODS, 4, 100)
    first = simulation.coverage_run(*arguments, seed=9)
    again = simulation.coverage_run(*arguments, seed=9)
    other = simulation.coverage_run(*arguments, seed=10)
    pd.testing.assert_frame_equal(first, again)
    assert list(first.method) == list(simulation.DEFAULT_METHODS)
    assert not first.mean_log_width.equals(other.mean_log_width)


def test_ar1_has_requested_stationary_sd_and_phi():
    rng = np.random.default_rng(1)
    series = np.stack([simulation.ar1_series(200, 0.4, 0.7, rng) for _ in range(2000)])
    assert series.std() == pytest.approx(0.4, rel=0.03)
    assert np.mean(series[:, 1:] * series[:, :-1]) / series.var() == pytest.approx(0.7, abs=0.02)
    assert series[:, 0].std() == pytest.approx(0.4, rel=0.06)


def test_simulated_sides_fill_the_level_days_leave_day_one_empty_and_share_the_baseline_week_effect():
    truth = components(sd_week=0.5, phi=0.9)
    positions = np.array([0, 1, 2, 7, 8, 20])
    (error_a, hours_a), (error_b, hours_b) = simulation.simulate_sides(truth, [0, 0, 1], positions,
                                                                       np.random.default_rng(2))
    assert error_a.shape == hours_a.shape == (3, 1, 6, simulation.SIMULATED_DAY_COUNT)
    assert (error_a[..., 0] == 0).all() and (hours_b[..., 0] == 0).all()
    assert (error_a[..., 1] == error_a[..., 2]).all() and (hours_a[..., 1:] == 168.0).all()
    assert (error_b[0] == error_b[1]).all() and (error_b[1] == error_b[2]).all()


def test_week_effect_is_the_ar1_over_the_calendar_read_at_the_week_positions():
    truth = components(mu=0.0, sd_block=0.0, sd_community=0.0, sd_residual=0.0, sd_baseline_week=0.0,
                       sd_week=0.5, phi=0.9)
    positions = np.array([0, 1, 2, 7, 8, 20])
    block_index = [0, 0, 1]
    (error_a, _), (error_b, _) = simulation.simulate_sides(truth, block_index, positions, np.random.default_rng(6))
    rng = np.random.default_rng(6)
    rng.normal(size=2)
    rng.normal(size=len(block_index))
    rng.normal(size=len(positions))
    calendar = simulation.ar1_series(int(positions.max()) + 1, truth.sd_week, truth.phi, rng)
    log_ratio = np.log(error_a[:, 0, :, 2]) - np.log(error_b[:, 0, :, 2])
    for community in range(len(block_index)):
        np.testing.assert_allclose(log_ratio[community], calendar[positions], atol=1e-12)
    assert not np.allclose(log_ratio[0], calendar[:len(positions)])


def test_community_log_ratios_average_to_the_identity_weight_statistic():
    truth = components()
    block_index = np.repeat(np.arange(4), 3)
    positions = np.arange(10)
    side_a, side_b = simulation.simulate_sides(truth, block_index, positions, np.random.default_rng(4))
    d = simulation.community_log_ratios(side_a, side_b, DAYS)
    means, dropped = intervals.two_way_statistic(side_a, side_b, block_index, DAYS, DAYS,
                                                 np.ones((1, 4), dtype=int), np.ones((1, 10), dtype=int))
    assert dropped == 0
    assert means[0] == pytest.approx(d.mean(), abs=1e-12)


def test_week_log_ratios_from_week_sums():
    rows = []
    for community in (1, 2):
        for arm_scale, arm in ((2.0, "a"), (1.0, "b")):
            for week_start in pd.date_range("2025-06-02", periods=3, freq="7D", tz="Europe/Vienna"):
                for lead_day in (1, 2, 3):
                    rows.append(dict(community_id=community, arm=arm, tier="aifs", seed=1,
                                     origin=week_start.tz_convert("UTC"),
                                     lead_day=lead_day, sum_abs_error=arm_scale * 10.0 * lead_day, n_hours=24,
                                     target="consumption"))
    sums = intervals.WeekSums(pd.DataFrame(rows))
    frame = simulation.week_log_ratios(sums, [1, 2], ("a", "aifs"), ("b", "aifs"), [1, 2])
    assert len(frame) == 6
    assert frame.y.to_numpy() == pytest.approx(np.log(2.0))
    assert sorted(frame.week_position.unique()) == [0, 1, 2]
    assert (frame.hours == 48).all()


def band_designs(n_blocks=4, per_block=2, n_weeks=20, generation_weeks=None):
    """Two targets on overlapping ISO weeks, real-looking block keys (floats, as in the admitted table)"""
    block_keys = np.repeat(np.arange(n_blocks, dtype=float) + 1.0, per_block)
    designs = {}
    for target, first_week, changes in (("consumption", 202523, dict(mu=-0.05)),
                                        ("generation", 202535, dict(mu=0.02, sd_week=0.1, phi=0.4))):
        weeks = n_weeks if target == "consumption" or generation_weeks is None else generation_weeks
        labels = np.array([first_week + offset for offset in range(weeks)])
        designs[target] = simulation.TargetDesign(components(**changes), block_keys, labels, np.arange(weeks))
    return designs


def test_ucov_tuning_like_contrast_calibrates():
    from scripts.evaluation import simulate_interval_coverage as entry

    for target in ("consumption", "generation"):
        definition = entry.CONTRASTS[f"T3_tuning_like_{target}"]
        assert (definition["arm"], definition["table"], definition["group"]) == ("xgboost_level", "roster",
                                                                                 "tuning_like")
        assert entry.CALIBRATION_GROUPS["tuning_like"][target] == ["xgboost", "xgboost_level"]
    assert all("xgboost_level" not in arms for arms in entry.CALIBRATION_GROUPS["default_roster"].values())

    truth = components(sd_block=0.1, sd_community=0.15, sd_week=0.2, phi=0.5, sd_residual=0.25, sd_baseline_week=0.3)
    n_blocks, per_block, n_weeks = 30, 2, 120
    communities = np.arange(n_blocks * per_block) + 100
    block_index = np.repeat(np.arange(n_blocks), per_block)
    (error_a, _), (error_b, _) = simulation.simulate_sides(truth, block_index, np.arange(n_weeks),
                                                           np.random.default_rng(21))
    mondays = pd.date_range("2025-06-02 03:00", periods=n_weeks, freq="7D", tz="Europe/Vienna").tz_convert("UTC")
    rows = []
    for position, community in enumerate(communities):
        for week, origin in enumerate(mondays):
            for arm, error in (("xgboost_level", error_a), ("xgboost", error_b)):
                for lead_day in (1, 2, 3):
                    rows.append(dict(community_id=community, arm=arm, tier="aifs", seed=1, origin=origin,
                                     lead_day=lead_day,
                                     sum_abs_error=float(error[position, 0, week, lead_day - 1]), n_hours=24,
                                     target="consumption"))
    sums = intervals.WeekSums(pd.DataFrame(rows))
    d = pd.Series(np.zeros(len(communities)), index=communities)
    spec = intervals.ContrastSpec(dict(target="consumption", arm="xgboost_level", tier="aifs"), "consumption", d,
                                  ("xgboost_level", "aifs"), ("xgboost", "aifs"), "24-72h", "24-72h")
    other = intervals.ContrastSpec(dict(target="consumption", arm="chronos2", tier="aifs"), "consumption", d,
                                   ("chronos2", "aifs"), ("xgboost", "aifs"), "24-72h", "24-72h")
    by_group = {"tuning_like": (dict(roster=[other, spec], weather_cost=[]), {"consumption": sums})}
    block_ids = pd.Series(block_index.astype(float) + 1.0, index=communities)
    calibration = entry.contrast_calibration(entry.CONTRASTS["T3_tuning_like_consumption"], by_group, block_ids)
    assert calibration["spec"] is spec
    estimate = calibration["components"]
    for name in ("sd_community", "sd_week", "sd_residual", "sd_baseline_week"):
        assert getattr(estimate, name) == pytest.approx(getattr(truth, name), rel=0.25), name
    assert estimate.mu == pytest.approx(truth.mu, abs=0.08)
    design = calibration["design"]
    assert list(design.block_keys) == list(block_ids.loc[communities])
    assert list(design.week_labels[:3]) == [202523, 202524, 202525]
    assert list(design.week_positions) == list(range(n_weeks))


def test_ucov_band_simultaneous_coverage_ge_pointwise():
    designs = band_designs()
    reading_targets = ["consumption", "generation", "consumption", "generation"]
    summary, readings = simulation.band_coverage_run(designs, reading_targets, rho=0.5, n_reps=40, n_resamples=200,
                                                     seed=3)
    assert summary["n_undefined"] == 0 and summary["n_reps"] == 40 and summary["n_readings"] == 4
    assert (readings.n_band_undefined == 0).all()
    assert (readings.band_coverage >= readings.pointwise_studentised_coverage).all()
    assert (readings.band_coverage >= readings.pointwise_two_way_coverage).all()
    assert summary["coverage"] <= readings.band_coverage.min()
    assert summary["mean_critical"] >= 1.96
    assert summary["mcse"] == pytest.approx(np.sqrt(summary["coverage"] * (1 - summary["coverage"]) / 40))
    assert list(readings.target) == reading_targets


def test_ucov_band_replication_uses_the_family_band_code_on_one_joint_draw():
    designs = band_designs(generation_weeks=12)
    reading_targets = ["consumption", "generation"]
    result = simulation.band_replication(designs, reading_targets, 0.0, 150, np.random.default_rng(8), 77)
    band = intervals.sup_t_band_detailed(result["estimates"], result["draws"])
    np.testing.assert_array_equal(band.lower, result["band"].lower)
    rng = np.random.default_rng(8)
    sides = {target: simulation.simulate_correlated_sides(designs[target].components,
                                                          np.unique(designs[target].block_keys,
                                                                    return_inverse=True)[1],
                                                          designs[target].week_positions, 1, 0.0, rng)[0]
             for target in reading_targets}
    block_union = np.unique(np.concatenate([designs[target].block_keys for target in reading_targets]))
    week_union = np.unique(np.concatenate([designs[target].week_labels for target in reading_targets]))
    assert len(week_union) == 24
    block_counts, week_counts = intervals.joint_draw_counts(block_union, week_union, 150, 77)
    for position, target in enumerate(reading_targets):
        side_a, side_b = sides[target]
        expected, _ = intervals.two_way_statistic(
            side_a, side_b, intervals.union_columns(block_union, designs[target].block_keys), DAYS, DAYS,
            block_counts, week_counts[:, intervals.union_columns(week_union, designs[target].week_labels)])
        np.testing.assert_array_equal(result["draws"][position], expected)
        assert result["estimates"][position] == pytest.approx(simulation.community_log_ratios(side_a, side_b,
                                                                                              DAYS).mean())


def admission_rule_file(tmp_path, min_reps=2000):
    path = tmp_path / "rule.yaml"
    path.write_text(f"coverage_rule:\n  min_coverage_plus_mcse: 0.925\n  mcse_z: 1.96\n  min_reps: {min_reps}\n")
    return path


def admission_full(rows, n_undefined=0):
    frame = pd.DataFrame(rows, columns=["family", "community_set", "phi_setting", "effect_correlation_rho",
                                        "coverage", "mcse", "n_reps"])
    return frame.assign(phi_values="consumption=0.5", n_readings=2, reading_targets="consumption consumption",
                        n_undefined=n_undefined, n_reps_run=frame.n_reps + n_undefined)


FAMILIES_SHA = "a" * 64
RULE_SHA = "b" * 64


def two_reading_families(*names):
    from types import SimpleNamespace

    return {name: SimpleNamespace(outcomes=[{}, {}]) for name in names}


def test_ucov_rule_applies_mcse(tmp_path):
    from rec_forecasting_benchmark.benchmark.scoring import family_evaluation
    from scripts.evaluation import evaluate_families
    from scripts.evaluation import simulate_interval_coverage as entry

    rule = family_evaluation.load_coverage_rule(admission_rule_file(tmp_path))
    full = admission_full([
        ("above", "late16", "estimated", 0.0, 0.95, 0.001, 2000),
        ("above", "late16", "estimated", 0.5, 0.92, 0.003, 2000),
        ("above", "late16", "estimated", 0.9, 0.94, 0.002, 2000),
        ("above", "late16", "0.9", 0.0, 0.50, 0.010, 2000),
        ("below", "late16", "estimated", 0.0, 0.92, 0.002, 2000),
        ("short", "late16", "estimated", 0.0, 0.99, 0.001, 1999),
    ])
    admission = entry.admission_table(full, rule).assign(families_sha12=FAMILIES_SHA[:12],
                                                         rule_sha12=RULE_SHA[:12]).set_index("family")
    assert admission.loc["above", "coverage"] == 0.92 and admission.loc["above", "effect_correlation_rho_at_min"] == 0.5
    assert admission.loc["above", "m"] == 2 and admission.loc["above", "n_undefined"] == 0
    assert admission.loc["above", "mcse"] == 0.003 and admission.loc["above", "phi"] == "estimated"
    assert bool(admission.loc["above", "holds"])
    assert not bool(admission.loc["below", "holds"])
    assert not bool(admission.loc["short", "holds"])
    lenient = family_evaluation.load_coverage_rule(admission_rule_file(tmp_path, min_reps=1000))
    assert bool(entry.admission_table(full, lenient).set_index("family").loc["short", "holds"])

    lines = entry.band_coverage_lines(admission.reset_index())
    assert lines[0].endswith(f",2000,2,{FAMILIES_SHA[:12]},{RULE_SHA[:12]}")
    parsed, handover = evaluate_families.parse_band_coverage(
        [line.removeprefix("--band_coverage ") for line in lines], two_reading_families("above", "below", "short"),
        FAMILIES_SHA, RULE_SHA)
    assert all(record["checked"] for record in handover.values())
    for name in ("above", "below", "short"):
        coverage, mcse, n_reps = parsed[(name, "late16")]
        row = admission.loc[name]
        assert (coverage, mcse, n_reps) == (row.coverage, row.mcse, row.n_reps)
        assert family_evaluation.band_coverage_rule_holds(coverage, mcse, n_reps, rule) == bool(row.holds)

    partly = admission_full([("partly", "early7", "estimated", 0.0, 0.95, 0.001, 2000),
                             ("partly", "early7", "estimated", 0.9, 0.96, 0.001, 1990)], n_undefined=0)
    partly.loc[1, ["n_undefined", "n_reps_run"]] = [10, 2000]
    row = entry.admission_table(partly, rule).iloc[0]
    assert row.n_reps == 1990 and row.n_undefined == 10 and row.coverage == 0.95 and not row.holds
    assert len(entry.band_coverage_lines(entry.admission_table(partly, rule).assign(
        families_sha12=FAMILIES_SHA[:12], rule_sha12=RULE_SHA[:12]))) == 1
    undefined = admission_full([("nan", "early7", "estimated", 0.0, 0.95, 0.001, 2000),
                                ("nan", "early7", "estimated", 0.9, np.nan, np.nan, 0)])
    with pytest.raises(ValueError, match="undefined"):
        entry.admission_table(undefined, rule)
    with pytest.raises(ValueError, match="undefined"):
        entry.band_coverage_lines(pd.DataFrame([dict(family="x", community_set="s", coverage=np.nan, mcse=np.nan,
                                                     n_reps=0, m=2, families_sha12="a", rule_sha12="b")]))
    with pytest.raises(ValueError, match="estimated"):
        entry.admission_table(admission_full([("x", "late16", "0", 0.0, 0.95, 0.001, 2000)]), rule)


TOY_FAMILIES = """version: 1
sources:
  main: main
community_sets:
  late: [1, 2, 3]
  split:
    consumption: [1, 2, 3]
    generation: [1, 2]
defaults:
  source: main
  window: 26w
  normalisation: raw
  levels: ["24-72h", "1"]
  metrics: [mae]
  common_start: none
  interval_methods: [two_way]
  n_resamples: 200
  seed: 20260919
families:
  three_readings:
    description: toy, three readings over two targets
    targets: [consumption, generation]
    selector_grid: {arms: [a, b, c], tiers: [aifs, analysis]}
    contrasts:
      - {name: b_vs_a_aifs, a: "b@aifs", b: "a@aifs"}
      - {name: c_vs_a_aifs, a: "c@aifs", b: "a@aifs"}
    outcomes:
      - {contrast: b_vs_a_aifs, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: c_vs_a_aifs, target: generation, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: c_vs_a_aifs, target: consumption, level: "24-72h", metric: mae, tier: aifs}
    band: {kind: sup_t, fallback: bonferroni}
  generation_only:
    description: toy, two readings of one target
    targets: [generation]
    selector_grid: {arms: [a, b, c], tiers: [aifs]}
    contrasts:
      - {name: b_vs_a_aifs, a: "b@aifs", b: "a@aifs"}
      - {name: c_vs_a_aifs, a: "c@aifs", b: "a@aifs"}
    outcomes:
      - {contrast: b_vs_a_aifs, target: generation, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: c_vs_a_aifs, target: generation, level: "24-72h", metric: mae, tier: aifs}
    band: {kind: sup_t, fallback: bonferroni}
  lead_day_reading:
    description: toy, a reading at lead day 1 the simulation does not model
    targets: [consumption]
    selector_grid: {arms: [a, b], tiers: [aifs]}
    contrasts:
      - {name: b_vs_a_aifs, a: "b@aifs", b: "a@aifs"}
    outcomes:
      - {contrast: b_vs_a_aifs, target: consumption, level: "1", metric: mae, tier: aifs}
    band: {kind: sup_t, fallback: bonferroni}
  no_band:
    description: toy, no outcomes
    targets: [consumption]
    selector_grid: {arms: [a, b], tiers: [aifs]}
    contrasts:
      - {name: b_vs_a_aifs, a: "b@aifs", b: "a@aifs"}
"""


def test_ucov_readings_and_targets_come_from_the_families_file(tmp_path):
    from rec_forecasting_benchmark.benchmark.scoring import family_evaluation
    from scripts.evaluation import simulate_interval_coverage as entry

    path = tmp_path / "families.yaml"
    path.write_text(TOY_FAMILIES)
    families, meta = family_evaluation.load_families(path)
    assert entry.family_reading_targets(families["three_readings"]) == ["consumption", "generation", "consumption"]
    assert entry.family_reading_targets(families["generation_only"]) == ["generation", "generation"]
    with pytest.raises(ValueError, match="24-72h"):
        entry.family_reading_targets(families["lead_day_reading"])
    with pytest.raises(ValueError, match="no outcomes"):
        entry.family_reading_targets(families["no_band"])
    admitted = pd.DataFrame(dict(community_id=[1, 2, 3], admitted_consumption=True, admitted_generation=True))
    arguments = entry.parse_arguments(["--output_dir", str(tmp_path), "--families", str(path)])
    assert entry.resolve_communities(arguments, "split", admitted) == {"consumption": [1, 2, 3], "generation": [1, 2]}
    assert entry.resolve_communities(arguments, "late", admitted) == {"consumption": [1, 2, 3], "generation": [1, 2, 3]}
    with pytest.raises(ValueError, match="not in"):
        entry.resolve_communities(arguments, "all_scored", admitted)


def test_ucov_rho_changes_the_simulated_draws_and_sets_the_between_reading_correlation():
    truth = components(mu=0.0, sd_block=0.0, sd_community=0.3, sd_week=0.0, phi=0.0, sd_residual=0.0,
                       sd_baseline_week=0.0)
    block_index = np.arange(4000)
    positions = np.arange(2)
    first = simulation.simulate_correlated_sides(truth, block_index, positions, 2, 0.0, np.random.default_rng(5))
    second = simulation.simulate_correlated_sides(truth, block_index, positions, 2, 0.9, np.random.default_rng(5))
    assert not np.allclose(first[1][0][0], second[1][0][0])

    def correlation(readings) -> float:
        effects = [np.log(side_a[0][:, 0, 0, 1]) - np.log(side_b[0][:, 0, 0, 1]) for side_a, side_b in readings]
        return float(np.corrcoef(effects[0], effects[1])[0, 1])

    assert correlation(first) == pytest.approx(0.0, abs=0.05)
    assert correlation(second) == pytest.approx(0.9, abs=0.03)
    for readings in (first, second):
        effect = np.log(readings[0][0][0][:, 0, 0, 1]) - np.log(readings[0][1][0][:, 0, 0, 1])
        assert effect.std() == pytest.approx(0.3, rel=0.05)
    with pytest.raises(ValueError, match="rho"):
        simulation.simulate_correlated_sides(truth, block_index, positions, 2, 1.5, np.random.default_rng(5))


def test_ucov_band_coverage_is_deterministic_given_seed():
    designs = band_designs()
    reading_targets = ["consumption", "consumption", "generation"]
    first = simulation.band_coverage_run(designs, reading_targets, 0.9, 6, 100, seed=12)
    again = simulation.band_coverage_run(designs, reading_targets, 0.9, 6, 100, seed=12)
    other = simulation.band_coverage_run(designs, reading_targets, 0.0, 6, 100, seed=12)
    assert first[0] == again[0]
    pd.testing.assert_frame_equal(first[1], again[1])
    assert first[0]["mean_critical"] != other[0]["mean_critical"]


def denominator_table(target: str, community_ids=(1, 2)) -> pd.DataFrame:
    from scripts.evaluation import score_benchmark

    rows = [dict(community_id=community, target=target, denominator=float(community), passes_floor=True)
            for community in community_ids]
    frame = pd.DataFrame(rows)
    for column in score_benchmark.DENOMINATOR_COLUMNS:
        if column not in frame:
            frame[column] = 1.0
    return frame


def test_ucov_denominators_default_to_the_per_target_tables_and_join_them(tmp_path):
    from scripts.evaluation import simulate_interval_coverage as entry

    defaults = entry.parse_arguments(["--output_dir", str(tmp_path / "out")])
    for template in (defaults.denominators_csv, defaults.reference_evaluation_dir):
        assert entry.TARGET_PLACEHOLDER in template and template.startswith(entry.DEFAULT_REFERENCE_EVALUATION_DIR)
    for target in entry.TARGETS:
        (tmp_path / target).mkdir()
        denominator_table(target).to_csv(tmp_path / target / "denominators.csv", index=False)
    joined = entry.load_denominators(str(tmp_path / "{target}" / "denominators.csv"))
    assert sorted(zip(joined.community_id, joined.target)) == sorted(
        (community, target) for community in (1, 2) for target in entry.TARGETS)
    single = entry.load_denominators(str(tmp_path / "consumption" / "denominators.csv"))
    assert set(single.target) == {"consumption"}
    denominator_table("consumption").to_csv(tmp_path / "generation" / "denominators.csv", index=False)
    with pytest.raises(ValueError, match="expected \\['generation'\\]"):
        entry.load_denominators(str(tmp_path / "{target}" / "denominators.csv"))


def write_check_tables(directory, control_arm: str, roster_rows):
    import json

    directory.mkdir(parents=True)
    columns = ["target", "arm", "tier", "lead_day", "mean_log_ratio"]
    pd.DataFrame(roster_rows, columns=columns).to_csv(directory / "roster.csv", index=False)
    (directory / "evaluation_provenance.json").write_text(json.dumps({"control_arm": control_arm}))


def test_ucov_point_estimate_check_reads_a_naive_control_roster_as_the_difference_to_xgboost(tmp_path):
    from scripts.evaluation import simulate_interval_coverage as entry

    definition = entry.CONTRASTS["T2_consumption_chronos2_vs_xgboost"]
    naive = tmp_path / "naive"
    write_check_tables(naive, "seasonal_naive_168", [
        ("consumption", "chronos2", "aifs", "24-72h", -0.40),
        ("consumption", "xgboost", "aifs", "24-72h", -0.10),
        ("consumption", "chronos2", "analysis", "24-72h", -0.90),
        ("consumption", "chronos2", "aifs", "1", -0.70),
        ("generation", "chronos2", "aifs", "24-72h", -0.50)])
    assert entry.check_against_reference(naive, definition, -0.30) == pytest.approx(0.0, abs=1e-12)
    assert entry.check_against_reference(naive, definition, -0.40) == pytest.approx(0.10)
    against_xgboost = tmp_path / "xgboost"
    write_check_tables(against_xgboost, entry.CONTROL, [("consumption", "chronos2", "aifs", "24-72h", -0.33)])
    assert entry.check_against_reference(against_xgboost, definition, -0.33) == 0.0
    missing_control = tmp_path / "missing"
    write_check_tables(missing_control, "seasonal_naive_168", [("consumption", "chronos2", "aifs", "24-72h", -0.4)])
    with pytest.raises(ValueError, match="arm xgboost"):
        entry.check_against_reference(missing_control, definition, -0.3)


def test_ucov_handover_line_is_checked_against_readings_and_file_hashes():
    from scripts.evaluation import evaluate_families

    families = two_reading_families("fam")
    line = f"fam@late16=0.95,0.004,2000,2,{FAMILIES_SHA[:12]},{RULE_SHA[:12]}"
    parsed, handover = evaluate_families.parse_band_coverage([line], families, FAMILIES_SHA, RULE_SHA)
    assert parsed[("fam", "late16")] == (0.95, 0.004, 2000) and handover["fam@late16"]["checked"]
    with pytest.raises(ValueError, match="declares 2"):
        evaluate_families.parse_band_coverage([line.replace(",2000,2,", ",2000,3,")], families, FAMILIES_SHA,
                                              RULE_SHA)
    with pytest.raises(ValueError, match="families file"):
        evaluate_families.parse_band_coverage([line], families, "c" * 64, RULE_SHA)
    with pytest.raises(ValueError, match="rule file"):
        evaluate_families.parse_band_coverage([line], families, FAMILIES_SHA, "c" * 64)
    with pytest.raises(ValueError, match="expects"):
        evaluate_families.parse_band_coverage(["fam@late16=0.95,0.004,2000"], families, FAMILIES_SHA, RULE_SHA)
    with pytest.raises(ValueError, match="expects"):
        evaluate_families.parse_band_coverage(["fam@late16=0.95,0.004,2000,2"], families, FAMILIES_SHA, RULE_SHA)


def ladder_design():
    return {"consumption": band_designs()["consumption"]}


@pytest.mark.parametrize("rho", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_ucov_ladder_identity_holds_exactly_in_every_replication(rho):
    designs = ladder_design()
    for replication in range(5):
        result = simulation.band_replication(designs, ["consumption"] * 3, rho, 100,
                                             np.random.default_rng(replication), 31 + replication,
                                             {"consumption": (2, 0, 1)})
        assert result["estimates"][1] == result["estimates"][2] + result["estimates"][0]
        np.testing.assert_array_equal(result["draws"][1], result["draws"][2] + result["draws"][0])
        assert result["truths"][1] == result["truths"][2] + result["truths"][0]
        assert np.isfinite(result["band"].lower).all()


def test_ucov_ladder_base_readings_keep_their_marginal_law_and_take_a_negative_correlation():
    """Community-level effects over many communities (week effects off), then the AR(1) week effect over many weeks
    of one community (community effects off): each base reading keeps mean, sd and lag-1 correlation of the
    target's components, and the two readings correlate with rho, negative included."""
    levels = components(sd_block=0.2, sd_community=0.3, sd_week=0.0, sd_residual=0.0)
    weeks = components(sd_block=0.0, sd_community=0.0, sd_week=0.25, phi=0.6, sd_residual=0.0)

    def effects(truth, block_index, positions, rho):
        readings = simulation.simulate_identity_sides(truth, block_index, positions, rho, np.random.default_rng(9))
        return [np.log(side_a[0][:, 0, :, 1]) - np.log(side_b[0][:, 0, :, 1]) for side_a, side_b in readings]

    for rho in (-0.5, 0.0, 0.9):
        first, second = effects(levels, np.repeat(np.arange(3000), 2), np.arange(1), rho)
        for effect in (first[:, 0], second[:, 0]):
            assert effect.mean() == pytest.approx(levels.mu, abs=0.02)
            assert effect.std() == pytest.approx(np.sqrt(0.2 ** 2 + 0.3 ** 2), rel=0.05)
        assert np.corrcoef(first[:, 0], second[:, 0])[0, 1] == pytest.approx(rho, abs=0.05)
        first, second = effects(weeks, np.zeros(1, dtype=int), np.arange(6000), rho)
        for series in (first[0], second[0]):
            assert series.std() == pytest.approx(0.25, rel=0.08)
            assert np.corrcoef(series[:-1], series[1:])[0, 1] == pytest.approx(0.6, abs=0.05)
        assert np.corrcoef(first[0], second[0])[0, 1] == pytest.approx(rho, abs=0.06)
    with pytest.raises(ValueError, match="rho"):
        simulation.simulate_identity_sides(levels, np.zeros(1, dtype=int), np.arange(1), -1.5,
                                           np.random.default_rng(9))
    with pytest.raises(ValueError, match="rho"):
        simulation.simulate_correlated_sides(levels, np.zeros(1, dtype=int), np.arange(1), 2, -0.5,
                                             np.random.default_rng(9))


def test_ucov_negative_effect_correlation_runs_and_reports_the_reading_correlation():
    summary, readings = simulation.band_coverage_run(ladder_design(), ["consumption"] * 3, -0.5, 30, 100, seed=4,
                                                     identities={"consumption": (0, 1, 2)})
    assert summary["n_undefined"] == 0 and np.isfinite(summary["coverage"])
    assert summary["reading_correlation_min"] < 0 < summary["reading_correlation_max"]
    assert readings.true_value.iloc[2] == readings.true_value.iloc[0] + readings.true_value.iloc[1]
    single, _ = simulation.band_coverage_run(ladder_design(), ["consumption"], 0.0, 5, 100, seed=4)
    assert np.isnan(single["reading_correlation_mean"])


LADDER_FAMILIES = """version: 1
sources:
  main: main
community_sets:
  late: [1, 2, 3, 4, 5, 6, 7, 8]
defaults:
  source: main
  window: 26w
  normalisation: raw
  levels: ["24-72h"]
  metrics: [mae]
  common_start: none
  interval_methods: [two_way]
  n_resamples: 100
  seed: 20260919
families:
  ladder:
    description: toy stage ladder, total reading first
    targets: [consumption]
    selector_grid: {arms: [x, y, z], tiers: [aifs]}
    contrasts:
      - {name: x_vs_z, a: "x@aifs", b: "z@aifs"}
      - {name: x_vs_y, a: "x@aifs", b: "y@aifs"}
      - {name: y_vs_z, a: "y@aifs", b: "z@aifs"}
    outcomes:
      - {contrast: x_vs_z, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: y_vs_z, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: x_vs_y, target: consumption, level: "24-72h", metric: mae, tier: aifs}
    band: {kind: sup_t, fallback: bonferroni}
  cyclic:
    description: toy cycle without the identity
    targets: [consumption]
    selector_grid: {arms: [x, y, z], tiers: [aifs]}
    contrasts:
      - {name: x_vs_y, a: "x@aifs", b: "y@aifs"}
      - {name: y_vs_z, a: "y@aifs", b: "z@aifs"}
      - {name: z_vs_x, a: "z@aifs", b: "x@aifs"}
    outcomes:
      - {contrast: x_vs_y, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: y_vs_z, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: z_vs_x, target: consumption, level: "24-72h", metric: mae, tier: aifs}
    band: {kind: sup_t, fallback: bonferroni}
  four_selectors:
    description: toy four-selector ladder, two cycles
    targets: [consumption]
    selector_grid: {arms: [w, x, y, z], tiers: [aifs]}
    contrasts:
      - {name: x_vs_y, a: "x@aifs", b: "y@aifs"}
      - {name: x_vs_w, a: "x@aifs", b: "w@aifs"}
      - {name: w_vs_y, a: "w@aifs", b: "y@aifs"}
      - {name: y_vs_z, a: "y@aifs", b: "z@aifs"}
      - {name: x_vs_z, a: "x@aifs", b: "z@aifs"}
    outcomes:
      - {contrast: x_vs_y, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: x_vs_w, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: w_vs_y, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: y_vs_z, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: x_vs_z, target: consumption, level: "24-72h", metric: mae, tier: aifs}
    band: {kind: sup_t, fallback: bonferroni}
  exchangeable:
    description: toy, two readings per target, no cycle
    targets: [consumption, generation]
    selector_grid: {arms: [x, y, z], tiers: [aifs]}
    contrasts:
      - {name: y_vs_x, a: "y@aifs", b: "x@aifs"}
      - {name: z_vs_x, a: "z@aifs", b: "x@aifs"}
    outcomes:
      - {contrast: y_vs_x, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: z_vs_x, target: consumption, level: "24-72h", metric: mae, tier: aifs}
      - {contrast: y_vs_x, target: generation, level: "24-72h", metric: mae, tier: aifs}
    band: {kind: sup_t, fallback: bonferroni}
"""


def test_ucov_ladder_structure_is_read_from_the_contrasts_not_the_name(tmp_path):
    from rec_forecasting_benchmark.benchmark.scoring import family_evaluation
    from scripts.evaluation import simulate_interval_coverage as entry

    path = tmp_path / "families.yaml"
    path.write_text(LADDER_FAMILIES)
    families, _ = family_evaluation.load_families(path)
    assert entry.ladder_identities(families["ladder"]) == {"consumption": (2, 1, 0)}
    assert entry.ladder_identities(families["exchangeable"]) == {}
    with pytest.raises(ValueError, match="does not hold"):
        entry.ladder_identities(families["cyclic"])
    with pytest.raises(ValueError, match="2 cycle"):
        entry.ladder_identities(families["four_selectors"])


def test_ucov_family_band_entrypoint_is_identical_with_two_workers_and_hands_over_a_checked_line(tmp_path,
                                                                                                 monkeypatch):
    import json
    from types import SimpleNamespace

    from rec_forecasting_benchmark.benchmark.scoring import family_evaluation
    from scripts.evaluation import evaluate_families, score_benchmark
    from scripts.evaluation import simulate_interval_coverage as entry

    families_path = tmp_path / "families.yaml"
    families_path.write_text(LADDER_FAMILIES)
    rule_path = admission_rule_file(tmp_path, min_reps=4)
    admitted = tmp_path / "admitted.csv"
    pd.DataFrame(dict(community_id=range(1, 9))).to_csv(admitted, index=False)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "cell.parquet").write_bytes(b"")
    pd.DataFrame(dict(cell_id=["a", "b", "c"])).to_csv(predictions / score_benchmark.CELL_INDEX_FILE, index=False)
    denominators = tmp_path / "denominators.csv"
    denominators.write_text("community_id\n1\n")
    designs = band_designs()

    def calibration(definition, by_group, block_ids):
        design = designs[definition["target"]]
        return dict(design=design, components=design.components, community_ids=list(range(1, 9)),
                    log_ratios=np.zeros(16), spec=SimpleNamespace(d=pd.Series([0.1, 0.2])))

    monkeypatch.setattr(entry, "resolve_communities", lambda arguments, setting, frame: {
        "consumption": list(range(1, 9)), "generation": list(range(1, 9))})
    monkeypatch.setattr(entry, "calibration_specs", lambda arguments, communities, groups: ({}, None, 0))
    monkeypatch.setattr(entry, "contrast_calibration", calibration)
    monkeypatch.setattr(score_benchmark, "load_block_ids", lambda frame: None)

    def run(workers):
        out_dir = tmp_path / f"workers_{workers}"
        assert entry.main(["--family_band", "--family", "ladder", "--family", "exchangeable", "--community_set",
                           "late", "--families", str(families_path), "--tuning_rule", str(rule_path), "--admitted_csv",
                           str(admitted), "--predictions_dir", str(predictions), "--denominators_csv",
                           str(denominators), "--n_reps", "4", "--phi", "estimated,0.5", "--rho", "0,0.9",
                           "--rho_base=-0.5,0.5", "--n_workers", str(workers), "--output_dir", str(out_dir)]) == 0
        return out_dir

    one, two = run(1), run(2)
    for name in ("band_coverage.csv", "band_coverage_full.csv", "band_coverage_readings.csv", "components.csv",
                 "band_coverage_args.txt"):
        assert (one / name).read_bytes() == (two / name).read_bytes(), name
    full = pd.read_csv(two / "band_coverage_full.csv").set_index("family")
    assert set(full.loc["ladder"].effect_correlation_rho) == {-0.5, 0.5}
    assert set(full.loc["exchangeable"].effect_correlation_rho) == {0.0, 0.9}
    assert (full.loc["ladder"].scheme == "ladder_identity").all()
    assert (full.loc["exchangeable"].scheme == "exchangeable_effects").all()
    assert {"reading_correlation_mean", "reading_correlation_min", "reading_correlation_max"} <= set(full.columns)
    readings = pd.read_csv(two / "band_coverage_readings.csv", float_precision="round_trip")
    ladder = readings[readings.family == "ladder"].groupby(["phi_setting", "effect_correlation_rho"])
    for _, group in ladder:
        truth = group.set_index("reading").true_value
        assert truth[0] == truth[1] + truth[2]
    probe = pd.read_csv(two / "probe.csv")
    assert (probe.peak_rss_largest_child_mb > 0).all() and probe.peak_rss_scope.str.contains("worker").all()

    provenance = json.loads((two / "provenance.json").read_text())
    assert provenance["admitted_csv"]["sha256"] == entry.file_sha256(admitted)
    assert provenance["cell_index"]["n_rows"] == 3
    assert provenance["cell_index"]["absolute_path"] == str((predictions / "cell_index.csv").resolve())
    assert provenance["schemes"] == {"ladder": "ladder_identity", "exchangeable": "exchangeable_effects"}
    assert provenance["effect_correlation_rho_base_grid"] == [-0.5, 0.5]

    families, _ = family_evaluation.load_families(families_path)
    lines = [line.removeprefix("--band_coverage ") for line in (two / "band_coverage_args.txt").read_text().split("\n")
             if line]
    assert len(lines) == 2
    parsed, handover = evaluate_families.parse_band_coverage(lines, families, entry.file_sha256(families_path),
                                                             entry.file_sha256(rule_path))
    assert handover["ladder@late"]["m"] == 3 and handover["exchangeable@late"]["m"] == 3
    with pytest.raises(ValueError, match="rule file"):
        evaluate_families.parse_band_coverage(lines, families, entry.file_sha256(families_path),
                                              entry.file_sha256(admitted))
