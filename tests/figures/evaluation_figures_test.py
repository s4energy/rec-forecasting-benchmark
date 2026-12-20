"""Month heatmap, lead-day profile, community distribution, coverage and hourly error figures, and the figure entry
point on score tables."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from rec_forecasting_benchmark.benchmark.figures import evaluation_figures
from scripts.figures import make_evaluation_figures

CODES = pd.DataFrame({"community_id": [1, 2], "community_code": ["S01", "S02"]})


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def mase_table(target="consumption"):
    special = {(1, 1): 0.2, (2, 2): 3.5}
    return pd.DataFrame([dict(community_id=community, target=target, arm="xgboost", tier="aifs", month=month,
                              mase=special.get((community, month), 1.0), skill=0.1)
                         for community in (1, 2) for month in range(1, 13)])


def test_heatmap_clips_the_colour_range_per_metric():
    mesh = evaluation_figures.plot_month_heatmap(mase_table(), "consumption", CODES,
                                                 metric="mase").axes[0].collections[0]
    assert mesh.get_clim() == (0, 4)
    r2 = mase_table().assign(r2=0.5)
    assert evaluation_figures.plot_month_heatmap(r2, "consumption", CODES).axes[0].collections[0].get_clim() == (0, 100)
    mesh = evaluation_figures.plot_month_heatmap(mase_table(), "consumption", CODES,
                                                 metric="skill").axes[0].collections[0]
    assert mesh.get_clim() == (-50, 50) and mesh.get_cmap().name == "RdBu"


def test_heatmap_prints_values_above_the_range_unclipped_and_labels_rows_by_code():
    table = mase_table().assign(mase=lambda frame: frame.mase.where(frame.month != 3, 5.678))
    fig = evaluation_figures.plot_month_heatmap(table, "consumption", CODES, metric="mase")
    texts = [text.get_text() for text in fig.axes[0].texts]
    assert "5.68" in texts and "0.20" in texts
    assert [label.get_text() for label in fig.axes[0].get_yticklabels()] == ["S01", "S02"]


def test_heatmap_refuses_a_community_without_code_and_a_second_target():
    with pytest.raises(KeyError):
        evaluation_figures.plot_month_heatmap(mase_table(), "consumption", CODES.iloc[:1], metric="mase")
    with pytest.raises(ValueError):
        evaluation_figures.plot_month_heatmap(mase_table("generation"), "consumption", CODES, metric="mase")


def lead_profile(arm):
    return pd.DataFrame({"target": "consumption", "arm": arm, "tier": ["analysis", "analysis", "aifs", "aifs"],
                         "contrast": ["lead day 2 vs 1", "lead day 3 vs 1"] * 2, "ratio": [1.1, 1.2, 1.15, 1.25],
                         "ci_low": [1.05, 1.1, 1.1, 1.2], "ci_high": [1.2, 1.3, 1.2, 1.3]})


def test_lead_day_profile_title_names_the_arm_and_marks_the_control():
    fig = evaluation_figures.plot_lead_day_profile(lead_profile("chronos2"), ["analysis", "aifs"],
                                                   title=make_evaluation_figures.lead_day_title("chronos2", "xgboost"))
    assert fig.axes[0].get_title() == "chronos2"
    assert [text.get_text() for text in fig.axes[0].get_legend().get_texts()] == ["analysis", "aifs"]
    assert make_evaluation_figures.lead_day_title("xgboost", "xgboost") == "xgboost (control)"
    assert evaluation_figures.plot_lead_day_profile(lead_profile("x"), ["aifs"]).axes[0].get_title() == ""


def test_lead_day_profile_refuses_two_arms():
    with pytest.raises(ValueError):
        evaluation_figures.plot_lead_day_profile(pd.concat([lead_profile("a"), lead_profile("b")]), ["aifs"])


def per_community():
    return pd.DataFrame([dict(community_id=community, target="generation", arm=arm, ratio=0.8 + 0.05 * community)
                         for community in (1, 2) for arm in ("ridge", "xgboost")])


def test_community_distribution_draws_one_point_per_row_and_a_stratum_legend():
    strata = pd.DataFrame({"community_id": [1, 2], "generation_stratum": ["mixed", "pv"]})
    fig = evaluation_figures.plot_community_distribution(per_community(), ["ridge", "xgboost"], strata=strata,
                                                         community_codes=CODES)
    assert sum(len(collection.get_offsets()) for collection in fig.axes[0].collections) == 4
    assert [text.get_text() for text in fig.axes[0].get_legend().get_texts()] == ["mixed", "pv"]
    with pytest.raises(KeyError):
        evaluation_figures.plot_community_distribution(per_community(), ["ghost"])


def coverage_frame():
    rows = []
    for contrast, value in (("T1_consumption", 0.908), ("T2_consumption", 0.927)):
        for phi, method in (("estimated", "two_way"), ("estimated", "t"), ("0.6", "two_way")):
            rows.append(dict(contrast=contrast, phi_setting=phi, method=method,
                             coverage=value if (phi, method) == ("estimated", "two_way") else 0.5, mc_se=0.01))
    return pd.DataFrame(rows)


def test_coverage_draws_the_estimated_rows_of_one_target():
    fig = evaluation_figures.plot_coverage(coverage_frame())
    assert isinstance(fig, Figure)
    assert [label.get_text() for label in fig.axes[0].get_yticklabels()] == ["T1_consumption", "T2_consumption"]
    with pytest.raises(ValueError):
        evaluation_figures.plot_coverage(pd.concat([coverage_frame(),
                                                    coverage_frame().assign(contrast="T1_generation")]))


def test_hourly_figure_has_one_panel_per_target_and_one_line_per_arm():
    rows = [dict(target=target, arm=arm, hour=hour, median=10.0, q25=8.0, q75=12.0)
            for target in ("consumption", "generation") for arm in ("timestral_209m", "seasonal_naive_168")
            for hour in range(24)]
    fig = evaluation_figures.plot_hourly_normalised_mae(pd.DataFrame(rows), ["seasonal_naive_168", "timestral_209m"])
    assert len(fig.axes) == 2
    assert [len(ax.lines) for ax in fig.axes] == [2, 2]
    assert "timestral_209m" in [text.get_text() for text in fig.axes[1].get_legend().get_texts()]


def test_entrypoint_options_parse_with_defaults():
    base = ["--evaluation_dir", "s", "--output_dir", "o"]
    assert make_evaluation_figures.parse_arguments(base).lead_day_profile_arms == ["seasonal_naive_168"]
    parsed = make_evaluation_figures.parse_arguments(base + ["--lead_day_profile_arms", "xgboost,chronos2", "tirex2"])
    assert parsed.lead_day_profile_arms == ["xgboost", "chronos2", "tirex2"]
    with pytest.raises(SystemExit):
        make_evaluation_figures.parse_arguments(base + ["--predictions_dir", "p"])


def test_main_draws_roster_and_family_forests_and_records_provenance(tmp_path):
    scores = tmp_path / "scores"
    (scores / "breakdown").mkdir(parents=True)
    roster = pd.DataFrame([dict(target=target, arm=arm, tier="aifs", lead_day="24-72h", ratio=ratio,
                                ci_low=ratio - 0.1, ci_high=ratio + 0.1)
                           for target in ("consumption", "generation")
                           for arm, ratio in (("ridge", 1.1), ("chronos2", 0.9))])
    roster.to_csv(scores / "roster.csv", index=False)
    columns = ["target", "arm", "tier", "lead_day", "ratio", "ci_low", "ci_high", "contrast"]
    for name in ("weather_cost.csv", "lead_day_profile.csv", "breakdown/per_community_roster.csv"):
        pd.DataFrame(columns=columns).to_csv(scores / name, index=False)
    family = tmp_path / "families" / "fam_a"
    family.mkdir(parents=True)
    pd.DataFrame([dict(contrast="a_vs_b", target="generation", lead_day="24-72h", metric="mae", ratio=0.95,
                       ci_low=0.9, ci_high=np.float64(1.0))]).to_csv(family / "estimates.csv", index=False)
    out_dir = tmp_path / "out"
    assert make_evaluation_figures.main(["--evaluation_dir", str(scores), "--output_dir", str(out_dir), "--tag", "t",
                                         "--families_dir", str(tmp_path / "families")]) == 0
    for target in ("consumption", "generation"):
        assert (out_dir / f"fig_roster_{target}_t.pdf").is_file() and (out_dir / f"fig_roster_{target}_t.png").is_file()
    assert (out_dir / "fig_family_generation_fam_a.png").is_file()
    provenance = json.loads((out_dir / "figures_provenance.json").read_text())
    assert sorted(entry["kind"] for entry in provenance["figures"]) == ["family", "roster", "roster"]
