import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

from rec_forecasting_benchmark.benchmark.figures import community_figures

ARMS_BY_TARGET = {"consumption": ["ridge", "sarimax", "xgboost"], "generation": ["ridge", "xgboost"]}


def make_per_community(n_communities=6, seed=0, with_stratum=True):
    random = np.random.default_rng(seed)
    rows = []
    for target, arms in ARMS_BY_TARGET.items():
        for arm in arms:
            for community_id in range(1, n_communities + 1):
                rows.append(dict(community_id=community_id, target=target, arm=arm,
                                 ratio=float(np.exp(random.normal(0.0, 0.2))),
                                 generation_stratum="pv" if community_id % 2 else "mixed"))
    frame = pd.DataFrame(rows)
    return frame if with_stratum else frame.drop(columns="generation_stratum")


def make_summary(per_community):
    geometric_mean = np.exp(np.log(per_community.ratio).groupby([per_community.target, per_community.arm]).mean())
    frame = geometric_mean.rename("ratio").reset_index()
    frame["ci_low"] = frame.ratio * 0.9
    frame["ci_high"] = frame.ratio * 1.1
    return frame


def strips(per_community, summary, arm_order=("ridge", "sarimax", "xgboost")):
    return community_figures.plot_ratio_strips_by_target(per_community, summary, list(arm_order), "ratio")


def plotted_points(fig):
    return sum(len(collection.get_offsets()) for ax in fig.axes for collection in ax.collections
               if isinstance(collection, PathCollection))


def test_matching_summary_passes():
    per_community = make_per_community()
    community_figures.check_summary_matches_communities(per_community, make_summary(per_community))


def test_mismatched_summary_raises():
    per_community = make_per_community()
    summary = make_summary(per_community)
    summary.loc[0, "ratio"] *= 1.001
    with pytest.raises(ValueError, match="geometric mean"):
        community_figures.check_summary_matches_communities(per_community, summary)
    with pytest.raises(ValueError, match="geometric mean"):
        strips(per_community, summary)


def test_arm_absent_for_one_target_leaves_empty_row():
    per_community = make_per_community()
    fig = strips(per_community, make_summary(per_community))
    generation_axes = fig.axes[1]
    assert [text.get_text() for text in generation_axes.texts] == [community_figures.NOT_RUN_NOTE]
    assert generation_axes.texts[0].get_position()[1] == 1
    plt.close(fig)


def test_arm_absent_for_both_targets_raises():
    per_community = make_per_community()
    with pytest.raises(KeyError, match="lstm"):
        community_figures.plot_ratio_strips_by_target(per_community, make_summary(per_community),
                                                      ["ridge", "lstm"], "ratio")


def test_nan_ratio_raises():
    per_community = make_per_community()
    summary = make_summary(per_community)
    per_community.loc[3, "ratio"] = np.nan
    with pytest.raises(ValueError, match="present and positive"):
        strips(per_community, summary)


def test_duplicate_row_raises():
    per_community = make_per_community()
    duplicated = pd.concat([per_community, per_community.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        strips(duplicated, make_summary(per_community))


def test_strip_points_equal_rows():
    per_community = make_per_community()
    fig = strips(per_community, make_summary(per_community))
    assert plotted_points(fig) == len(per_community)
    plt.close(fig)


def test_strips_without_stratum_column():
    per_community = make_per_community(with_stratum=False)
    fig = strips(per_community, make_summary(per_community))
    assert plotted_points(fig) == len(per_community)
    plt.close(fig)


def test_strips_are_deterministic():
    per_community = make_per_community()
    summary = make_summary(per_community)

    def offsets():
        fig = strips(per_community, summary)
        return [collection.get_offsets().data.copy() for ax in fig.axes for collection in ax.collections
                if isinstance(collection, PathCollection)]

    assert all(np.array_equal(left, right) for left, right in zip(offsets(), offsets()))
    plt.close("all")


def test_panels_keep_their_own_limits():
    per_community = make_per_community()
    per_community.loc[per_community.target == "generation", "ratio"] *= 3.0
    fig = strips(per_community, make_summary(per_community))
    assert fig.axes[0].get_xlim() != pytest.approx(fig.axes[1].get_xlim())
    plt.close(fig)


def test_pooled_label_names_the_pooled_ratio_in_the_legend():
    per_community = make_per_community()
    fig = community_figures.plot_ratio_strips_by_target(per_community, make_summary(per_community), ["ridge"],
                                                        "ratio", pooled_label="forecast-weather ratio")
    labels = [text.get_text() for legend in fig.legends for text in legend.get_texts()]
    assert "forecast-weather ratio" in labels and not any("AvgRelMAE" in label for label in labels)
