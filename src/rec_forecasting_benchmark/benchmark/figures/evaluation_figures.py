"""Diagnostic figures of the benchmark results: pure functions DataFrame -> Figure in the Matplotlib default style.

Rows follow the order the caller passes, never sorted by value. One target per figure (a table holding both
raises), so consumption and generation never share axes; the hourly error figure has one panel per target.
Community axes carry `community_code`, never a community id. `save_figure` writes a PDF and a PNG.

The month heatmap shows the pooled R^2 of `monthly_scores.py` or the MASE and skill of `monthly_mase_skill.py`.
"""

import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

FIGURE_WIDTH_IN = 6.4
PNG_DPI = 150
TARGETS = ("consumption", "generation")
MONTHS = tuple(range(1, 13))
RATIO_TICK_CANDIDATES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0,
                         2.5, 3.0, 4.0, 5.0, 7.0, 10.0)
JITTER_SEED = 0
MAX_RATIO_TICKS = 6
MIN_RATIO_TICKS = 3
ESTIMATED_PHI = "estimated"
TIER_MARKERS = {"analysis": "o", "aifs": "s"}


def save_figure(fig: Figure, path_stem: str | pathlib.Path) -> list[pathlib.Path]:
    """`<stem>.pdf` and `<stem>.png`"""
    path_stem = pathlib.Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [path_stem.with_suffix(".pdf"), path_stem.with_suffix(".png")]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=PNG_DPI)
    return paths


def single_target(frame: pd.DataFrame, column: str = "target") -> str:
    """The one target of `frame`; raises when it holds none or both"""
    targets = sorted(frame[column].dropna().unique()) if column in frame.columns else []
    if len(targets) != 1:
        raise ValueError(f"a figure carries exactly one target, got {targets}")
    return str(targets[0])


def new_figure(height: float, width: float = FIGURE_WIDTH_IN):
    """A constrained-layout figure of the given size in inches and its single axes"""
    fig = plt.figure(figsize=(width, height), layout="constrained")
    return fig, fig.add_subplot(1, 1, 1)


def colour_cycle(names) -> dict:
    """The Matplotlib default colours `C0`, `C1`, ... in the order of `names`"""
    return {name: f"C{position % 10}" for position, name in enumerate(names)}


def _ratio_ticks(low: float, high: float) -> list[float]:
    inside = [value for value in RATIO_TICK_CANDIDATES if low <= value <= high]
    if len(inside) < MIN_RATIO_TICKS:
        fine = MaxNLocator(nbins=MAX_RATIO_TICKS - 1, steps=[1, 2, 5, 10]).tick_values(low, high)
        return [float(value) for value in fine if low <= value <= high]
    stride = int(np.ceil(len(inside) / MAX_RATIO_TICKS))
    anchor = inside.index(1.0) if 1.0 in inside else 0
    return [value for position, value in enumerate(inside) if (position - anchor) % stride == 0]


def format_ratio_axis(ax, low: float, high: float, axis: str = "x") -> None:
    """Log axis over [low, high] plus a margin, ticks at round ratios printed as plain numbers"""
    span = np.log(high) - np.log(low)
    margin = 0.05 * (span if span > 0 else 1.0)
    limits = (float(np.exp(np.log(low) - margin)), float(np.exp(np.log(high) + margin)))
    ticks = _ratio_ticks(*limits)
    formatter = FuncFormatter(lambda value, _: f"{value:g}")
    scale_axis = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    (ax.set_xlim if axis == "x" else ax.set_ylim)(limits)
    scale_axis.set_major_locator(FixedLocator(ticks))
    scale_axis.set_major_formatter(formatter)
    scale_axis.set_minor_locator(NullLocator())


def require_columns(frame: pd.DataFrame, columns) -> None:
    """Raises KeyError when `frame` lacks any of `columns`"""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"table lacks the columns {missing}")


def plot_ratio_forest(table: pd.DataFrame, row_order: list[str], row_label_column: str, x_label: str,
                      reference: float = 1.0) -> Figure:
    """Point `ratio` with the horizontal interval `ci_low`-`ci_high` per row, rows top to bottom as `row_order`.

    The right-hand annotation `k/n` (`n_same_sign` of `n_communities`) appears when both columns exist.
    """
    require_columns(table, [row_label_column, "ratio", "ci_low", "ci_high"])
    single_target(table)
    if table[row_label_column].duplicated().any():
        raise ValueError(f"`{row_label_column}` is not unique: one row per label, the caller filters the table")
    indexed = table.set_index(row_label_column)
    absent = [label for label in row_order if label not in indexed.index]
    if absent:
        raise KeyError(f"rows {absent} are not in the table")
    rows = indexed.loc[list(row_order)]
    bounds = rows[["ratio", "ci_low", "ci_high"]]
    if bounds.isna().any().any() or (bounds <= 0).any().any():
        raise ValueError("ratio and interval bounds must be present and positive on a log axis")
    fig, ax = new_figure(max(2.0, 0.3 * len(rows) + 1.0))
    positions = np.arange(len(rows))
    ax.hlines(positions, rows.ci_low, rows.ci_high, color="C0")
    ax.plot(rows.ratio, positions, linestyle="none", marker="o", color="C0")
    ax.axvline(reference, color="black", linestyle="--", linewidth=0.8)
    ax.set_yticks(positions)
    ax.set_yticklabels(list(row_order))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    format_ratio_axis(ax, float(min(rows.ci_low.min(), reference)), float(max(rows.ci_high.max(), reference)))
    ax.set_xlabel(x_label)
    counts = ["n_same_sign", "n_communities"]
    if set(counts) <= set(rows.columns) and rows[counts].notna().any().any():
        right = ax.twinx()
        right.set_ylim(ax.get_ylim())
        right.set_yticks(positions)
        right.set_yticklabels([f"{int(row.n_same_sign)}/{int(row.n_communities)}"
                               if pd.notna(row.n_same_sign) and pd.notna(row.n_communities) else ""
                               for _, row in rows.iterrows()])
        right.tick_params(length=0)
    return fig


def against_lead_day_one(profile: pd.DataFrame) -> pd.DataFrame:
    """The rows against lead day 1; the step contrasts (e.g. 3 vs 2) have another base and leave the
    "ratio to lead day 1" axis"""
    return profile[profile.contrast.str.endswith(" vs 1")]


def plot_lead_day_profile(profile: pd.DataFrame, tiers: list[str], title: str | None = None) -> Figure:
    """Ratio of lead day 2 and 3 to lead day 1 (`contrast`) with its interval, one series per tier, one arm.

    `title` (the arm) becomes the axes title when given."""
    require_columns(profile, ["tier", "contrast", "ratio", "ci_low", "ci_high"])
    profile = against_lead_day_one(profile)
    single_target(profile)
    if "arm" in profile.columns and profile.arm.nunique() != 1:
        raise ValueError("a lead-day profile figure shows one arm; the caller filters the table")
    absent = [tier for tier in tiers if tier not in set(profile.tier)]
    if absent:
        raise KeyError(f"tiers {absent} are not in the profile")
    contrasts = list(dict.fromkeys(profile.contrast))
    fig, ax = new_figure(3.0)
    offsets = np.linspace(-0.08, 0.08, len(tiers)) if len(tiers) > 1 else [0.0]
    colours = colour_cycle(tiers)
    for tier, offset in zip(tiers, offsets):
        rows = profile[profile.tier == tier].set_index("contrast").loc[contrasts]
        positions = np.arange(len(contrasts)) + offset
        ax.vlines(positions, rows.ci_low, rows.ci_high, color=colours[tier])
        ax.plot(positions, rows.ratio, linestyle="none", marker=TIER_MARKERS.get(tier, "o"), color=colours[tier],
                label=tier)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(np.arange(len(contrasts)))
    ax.set_xticklabels(contrasts)
    ax.set_xlim(-0.5, len(contrasts) - 0.5)
    format_ratio_axis(ax, float(min(profile.ci_low.min(), 1.0)), float(max(profile.ci_high.max(), 1.0)), axis="y")
    ax.set_ylabel("MAE ratio to lead day 1")
    if title is not None:
        ax.set_title(title)
    ax.legend()
    return fig


def plot_community_distribution(per_community: pd.DataFrame, arm_order: list[str], strata: pd.DataFrame | None = None,
                                community_codes: pd.DataFrame | None = None,
                                y_label: str = "MAE ratio to control") -> Figure:
    """Box (no fliers) and jittered points of the per-community `ratio` per arm, arms left to right as `arm_order`.

    One target, one tier and one lead-day level per figure. With `strata` the points take a colour per
    generation stratum. With `community_codes` every community must have a code.
    """
    require_columns(per_community, ["community_id", "arm", "ratio"])
    single_target(per_community)
    for column in ("tier", "lead_day"):
        if column in per_community.columns and per_community[column].nunique() != 1:
            raise ValueError(f"one `{column}` per figure, got {sorted(per_community[column].unique())}")
    if community_codes is not None:
        require_columns(community_codes, ["community_id", "community_code"])
        unknown = sorted(set(per_community.community_id) - set(community_codes.community_id))
        if unknown:
            raise KeyError(f"communities {unknown} have no community code")
    absent = [arm for arm in arm_order if arm not in set(per_community.arm)]
    if absent:
        raise KeyError(f"arms {absent} are not in the table")
    stratum_of, stratum_colours = None, {}
    if strata is not None:
        require_columns(strata, ["community_id", "generation_stratum"])
        stratum_of = strata.set_index("community_id").generation_stratum
        stratum_colours = colour_cycle(sorted(stratum_of.unique()))
    fig, ax = new_figure(3.5)
    random = np.random.default_rng(JITTER_SEED)
    ax.boxplot([per_community[per_community.arm == arm].ratio.to_numpy() for arm in arm_order],
               positions=np.arange(len(arm_order)), showfliers=False)
    for position, arm in enumerate(arm_order):
        rows = per_community[per_community.arm == arm]
        jitter = random.uniform(-0.2, 0.2, len(rows))
        point_colours = ([stratum_colours[stratum_of[community]] for community in rows.community_id]
                         if stratum_of is not None else "C0")
        ax.scatter(position + jitter, rows.ratio, s=10, c=point_colours, zorder=3)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(np.arange(len(arm_order)))
    ax.set_xticklabels(list(arm_order), rotation=45, ha="right")
    ax.set_xlim(-0.6, len(arm_order) - 0.4)
    format_ratio_axis(ax, float(min(per_community.ratio.min(), 1.0)), float(max(per_community.ratio.max(), 1.0)),
                      axis="y")
    ax.set_ylabel(y_label)
    if stratum_of is not None:
        present = set(stratum_of.loc[per_community.community_id.unique()])
        ax.legend(handles=[Patch(color=colour, label=name) for name, colour in stratum_colours.items()
                           if name in present], title="generation stratum")
    return fig


def month_columns(months: pd.Series) -> list:
    """1-12 for integer calendar months; for "YYYY-MM" keys every month from the first to the last"""
    if pd.api.types.is_integer_dtype(months):
        return list(MONTHS)
    periods = pd.PeriodIndex(months.astype(str), freq="M")
    return [str(period) for period in pd.period_range(periods.min(), periods.max(), freq="M")]


MASE_COLOUR_MAX = 4.0

HEATMAP_METRICS = {
    "r2": dict(column="r2", scale=100.0, vmin=0.0, vmax=100.0, label="$R^2$ (%)", digits=0, cmap="viridis"),
    "mase": dict(column="mase", scale=1.0, vmin=0.0, vmax=MASE_COLOUR_MAX, label="MASE", digits=2, cmap="viridis"),
    "skill": dict(column="skill", scale=100.0, vmin=-50.0, vmax=50.0, label="Skill vs. seasonal naive (%)",
                  digits=0, cmap="RdBu"),
}


def plot_month_heatmap(monthly: pd.DataFrame, target: str, community_codes: pd.DataFrame,
                       metric: str = "r2") -> Figure:
    """Community x month of one metric, each cell printed with its value, colour range clipped.

    `metric="r2"`: pooled R^2 in percent, colour range 0-100. `metric="mase"`: column `mase` (MAE / fixed
    per-community scale), colour range 0-4. `metric="skill"`: column `skill` (1 - MAE / MAE of the weekly naive) in
    percent, diverging palette centred at 0, colour range -50 to +50. Values outside the range are drawn at the end
    colour and printed unclipped; a (community, month) without a value stays empty.

    Rows are the communities of `community_codes` in its order, labelled `community_code`. `monthly` holds one arm and
    one tier. `month` is an integer calendar month (columns 1-12) or a "YYYY-MM" key (every month between the first
    and the last).
    """
    if metric not in HEATMAP_METRICS:
        raise ValueError(f"metric must be one of {list(HEATMAP_METRICS)}, got {metric!r}")
    spec = HEATMAP_METRICS[metric]
    require_columns(monthly, ["community_id", "month", spec["column"]])
    require_columns(community_codes, ["community_id", "community_code"])
    if target not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}, got {target!r}")
    if "target" in monthly.columns and set(monthly.target.unique()) - {target}:
        raise ValueError(f"the monthly table holds targets other than {target!r}")
    for column in ("arm", "tier"):
        if column in monthly.columns and monthly[column].nunique() > 1:
            raise ValueError(f"one `{column}` per heatmap, got {sorted(monthly[column].unique())}")
    codes = community_codes.drop_duplicates("community_id")
    unknown = sorted(set(monthly.community_id) - set(codes.community_id))
    if unknown:
        raise KeyError(f"communities {unknown} have no community code")
    columns = month_columns(monthly.month)
    calendar = pd.api.types.is_integer_dtype(monthly.month)
    scaled = monthly.assign(shown=monthly[spec["column"]].astype(float) * spec["scale"])
    matrix = (scaled.pivot_table(index="community_id", columns="month", values="shown", aggfunc="first")
              .reindex(index=codes.community_id.tolist(), columns=columns))
    matrix.index = codes.community_code.tolist()
    fig, ax = new_figure(max(2.5, 0.3 * len(matrix) + 1.2), width=max(FIGURE_WIDTH_IN, 0.45 * len(columns) + 2.0))
    sns.heatmap(matrix, ax=ax, cmap=spec["cmap"], vmin=spec["vmin"], vmax=spec["vmax"], annot=True,
                fmt=f".{spec['digits']}f", cbar_kws=dict(label=spec["label"]))
    ax.set_xticklabels([str(month) for month in columns], rotation=0 if calendar else 90)
    ax.set_yticklabels(list(matrix.index), rotation=0)
    ax.set_xlabel("Calendar month" if calendar else "Month of forecast origin")
    ax.set_ylabel("community")
    return fig


def contrast_target(contrast: str) -> str:
    """The target named by an underscore-separated contrast name; raises unless exactly one is named"""
    found = [token for token in contrast.split("_") if token in TARGETS]
    if len(found) != 1:
        raise ValueError(f"contrast {contrast!r} names {len(found)} targets")
    return found[0]


def plot_coverage(coverage: pd.DataFrame, threshold: float = 0.925, nominal: float = 0.95,
                  contrast_order: list[str] | None = None, method_order: list[str] | None = None) -> Figure:
    """Simulated coverage per contrast and interval method with +-1.96 `mc_se`; rows `phi_setting == "estimated"`.

    Contrasts and methods keep the order of `contrast_order` / `method_order` (default: order of first
    appearance in the table). The contrasts of one figure all belong to one target.
    """
    require_columns(coverage, ["contrast", "phi_setting", "method", "coverage", "mc_se"])
    estimated = coverage[coverage.phi_setting.astype(str) == ESTIMATED_PHI]
    if estimated.empty:
        raise ValueError(f"no rows with phi_setting == {ESTIMATED_PHI!r}")
    targets = {contrast_target(contrast) for contrast in estimated.contrast.unique()}
    if len(targets) != 1:
        raise ValueError(f"a figure carries exactly one target, got {sorted(targets)}")
    contrasts = list(contrast_order) if contrast_order is not None else list(dict.fromkeys(estimated.contrast))
    methods = list(method_order) if method_order is not None else list(dict.fromkeys(estimated.method))
    colours = colour_cycle(methods)
    fig, ax = new_figure(max(2.5, 0.35 * len(contrasts) + 1.2))
    offsets = np.linspace(-0.3, 0.3, len(methods)) if len(methods) > 1 else [0.0]
    for method, offset in zip(methods, offsets):
        rows = estimated[estimated.method == method].set_index("contrast").reindex(contrasts)
        positions = np.arange(len(contrasts)) + offset
        ax.errorbar(rows.coverage, positions, xerr=1.96 * rows.mc_se, linestyle="none", marker="o",
                    color=colours[method], label=method)
    ax.axvline(nominal, color="black", linestyle="--", linewidth=0.8, label=f"nominal {nominal:g}")
    ax.axvline(threshold, color="black", linestyle=":", linewidth=0.8, label=f"threshold {threshold:g}")
    ax.set_yticks(np.arange(len(contrasts)))
    ax.set_yticklabels(contrasts)
    ax.set_ylim(len(contrasts) - 0.5, -0.5)
    ax.set_xlabel("Simulated coverage")
    ax.legend()
    return fig


def plot_hourly_normalised_mae(hourly: pd.DataFrame, arm_order: list[str]) -> Figure:
    """One panel per target: median over communities of the MAE at each local hour, in percent of the community's
    mean level over all evaluated hours (`error_strata.hourly_normalised_mae`), one line per arm, the band the
    interquartile range over communities. The y-axis is not shared: consumption and generation differ in level."""
    require_columns(hourly, ["target", "arm", "hour", "median", "q25", "q75"])
    targets = [target for target in TARGETS if target in set(hourly.target)]
    colours = colour_cycle(arm_order)
    fig, axes = plt.subplots(1, len(targets), figsize=(FIGURE_WIDTH_IN * len(targets) / 1.5, 3.5), squeeze=False,
                             layout="constrained")
    for ax, target in zip(axes[0], targets):
        for arm in arm_order:
            rows = hourly[(hourly.target == target) & (hourly.arm == arm)].sort_values("hour")
            if rows.empty:
                continue
            ax.fill_between(rows.hour, rows.q25, rows.q75, color=colours[arm], alpha=0.2, linewidth=0)
            ax.plot(rows.hour, rows["median"], color=colours[arm], label=arm)
        ax.set_title(target)
        ax.set_xlabel("Local hour of day")
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(0, 23)
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel("MAE, % of mean level")
    axes[0][-1].legend(handles=[Line2D([], [], color=colours[arm], label=arm) for arm in arm_order])
    return fig
