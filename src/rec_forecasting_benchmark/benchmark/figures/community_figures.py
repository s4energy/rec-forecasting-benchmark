"""Per-community ratio strips, a pure function DataFrame -> Figure in the Matplotlib default style.

The strips show, per target and arm, the ratio of every community as a dot and the pooled ratio with its interval;
the pooled ratio must be the geometric mean of the dots shown (`check_summary_matches_communities`), so a table mixing
tiers, lead windows or score directories raises. Rows follow `arm_order`, never sorted by value.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from rec_forecasting_benchmark.benchmark.figures.evaluation_figures import (FIGURE_WIDTH_IN, JITTER_SEED, TARGETS,
                                                                            colour_cycle, format_ratio_axis,
                                                                            require_columns)

POOLED_TOLERANCE = 1e-9
STRIP_JITTER = 0.28
ROW_HEIGHT_IN = 0.35
NOT_RUN_NOTE = "not run"


def check_summary_matches_communities(per_community: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Every pooled `ratio` equals exp(mean(log per-community ratio)) of the same (target, arm) within 1e-9"""
    require_columns(summary, ["target", "arm", "ratio"])
    if summary.duplicated(["target", "arm"]).any():
        raise ValueError("summary holds more than one row per (target, arm)")
    geometric_mean = np.exp(np.log(per_community.ratio).groupby([per_community.target, per_community.arm]).mean())
    pooled = summary.set_index(["target", "arm"]).ratio
    mismatched = []
    for key, value in geometric_mean.items():
        if key not in pooled.index:
            raise KeyError(f"summary has no row for (target, arm) {key}")
        if not np.isclose(pooled[key], value, rtol=POOLED_TOLERANCE, atol=0.0):
            mismatched.append((key, float(pooled[key]), float(value)))
    if mismatched:
        raise ValueError("pooled ratio differs from the geometric mean of the per-community ratios "
                         f"((target, arm), pooled, geometric mean): {mismatched}")


def _strip_values_shown(per_community: pd.DataFrame, pooled: pd.DataFrame, arm_order: list[str],
                        target: str) -> list[float]:
    shown = list(per_community[per_community.target == target].ratio) + [1.0]
    for arm in arm_order:
        if (target, arm) in pooled.index:
            shown += [pooled.loc[(target, arm), "ci_low"], pooled.loc[(target, arm), "ci_high"]]
    return shown


def plot_ratio_strips_by_target(per_community: pd.DataFrame, summary: pd.DataFrame, arm_order: list[str],
                                x_label: str, targets=TARGETS,
                                pooled_label: str = "AvgRelMAE, 95 % interval") -> Figure:
    """One panel per target, one row per arm of `arm_order` (top to bottom, shared across panels).

    Dots are the per-community ratios (coloured by `generation_stratum` when the column exists), the black diamond
    with the bar is the pooled ratio with `ci_low`-`ci_high`. An arm without rows for a target reads "not run" there.
    `pooled_label` names that pooled ratio in the legend.
    """
    require_columns(per_community, ["community_id", "target", "arm", "ratio"])
    require_columns(summary, ["target", "arm", "ratio", "ci_low", "ci_high"])
    if per_community.ratio.isna().any() or (per_community.ratio <= 0).any():
        raise ValueError("per-community ratios must be present and positive on a log axis")
    if per_community.duplicated(["community_id", "target", "arm"]).any():
        raise ValueError("duplicate (community_id, target, arm) rows in the per-community table")
    for column in ("tier", "lead_day"):
        if column in per_community.columns and per_community[column].nunique() != 1:
            raise ValueError(f"one `{column}` per figure, got {sorted(per_community[column].unique())}")
    per_community = per_community[per_community.target.isin(targets)]
    summary = summary[summary.target.isin(targets)]
    never = [arm for arm in arm_order if arm not in set(per_community.arm)]
    if never:
        raise KeyError(f"arms {never} have no per-community ratio for any of the targets {list(targets)}")
    check_summary_matches_communities(per_community, summary)
    pooled = summary.set_index(["target", "arm"])
    if pooled[["ratio", "ci_low", "ci_high"]].isna().any().any():
        raise ValueError("pooled ratio and interval must be present")
    stratified = "generation_stratum" in per_community.columns
    if stratified and per_community.generation_stratum.isna().any():
        raise ValueError("generation_stratum holds missing values")
    stratum_colours = colour_cycle(sorted(per_community.generation_stratum.unique())) if stratified else {}
    fig, axes = plt.subplots(1, len(targets), figsize=(FIGURE_WIDTH_IN * len(targets) / 1.5,
                                                       ROW_HEIGHT_IN * len(arm_order) + 1.5),
                             sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    random = np.random.default_rng(JITTER_SEED)
    for ax, target in zip(axes, targets):
        rows = per_community[per_community.target == target]
        shown = _strip_values_shown(per_community, pooled, arm_order, target)
        format_ratio_axis(ax, float(min(shown)), float(max(shown)))
        for position, arm in enumerate(arm_order):
            arm_rows = rows[rows.arm == arm]
            if arm_rows.empty:
                ax.text(0.5, position, NOT_RUN_NOTE, ha="center", va="center", style="italic",
                        transform=blended_transform_factory(ax.transAxes, ax.transData))
                continue
            jitter = random.uniform(-STRIP_JITTER, STRIP_JITTER, len(arm_rows))
            colours = [stratum_colours[value] for value in arm_rows.generation_stratum] if stratified else "C7"
            ax.scatter(arm_rows.ratio, position + jitter, s=12, c=colours, zorder=2)
            row = pooled.loc[(target, arm)]
            ax.hlines(position, row.ci_low, row.ci_high, color="black", zorder=3)
            ax.plot(row.ratio, position, marker="D", color="black", linestyle="none", zorder=4)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_yticks(np.arange(len(arm_order)))
        ax.set_yticklabels(list(arm_order))
        ax.set_ylim(len(arm_order) - 0.5, -0.5)
        ax.set_xlabel(x_label)
        ax.set_title(target)
    handles = [Line2D([], [], linestyle="none", marker="D", color="black", label=pooled_label)]
    if stratified:
        handles += [Line2D([], [], linestyle="none", marker="o", color=colour, label=f"community, {name}")
                    for name, colour in stratum_colours.items()]
    else:
        handles.append(Line2D([], [], linestyle="none", marker="o", color="C7", label="community"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    return fig
