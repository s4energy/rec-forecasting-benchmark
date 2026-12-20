"""Null target hours and outage hours inside the training windows of the benchmark origins.

The networks replace a null target hour of the training window by the window mean, the trees and ridge drop the
row. This module measures how often that happens: for every origin and window length, the hours of the half-open
interval [origin - window, origin) whose hourly target is null (`benchmark/run/data_loading.py`: the sum of all four
quarter hours, else null) and, descriptively, the hours the outage detector (`benchmark/run/masks.py`) flags.

An hour outside the series (before its first or after its last row) is no training row; it is not counted as
null and shows up in `hours_outside_series`.
"""

import pandas as pd

from rec_forecasting_benchmark.benchmark.run import cell_runner, grid, masks

TARGETS = ("consumption", "generation")
DEFAULT_WINDOWS = ("26w", "13w", "8w", "6w")
PER_ORIGIN_COLUMNS = ["community_id", "target", "origin", "window", "window_hours", "null_hours", "outage_hours",
                      "hours_outside_series"]
SUMMARY_KEYS = ["target", "window"]
SUMMARY_COLUMNS = ["n_origins", "n_origins_with_null", "share_of_origins_with_null", "max_null_hours",
                   "mean_null_share", "n_origins_with_outage", "share_of_origins_with_outage", "max_outage_hours",
                   "mean_outage_share"]


def grid_origins(spec: dict) -> pd.DatetimeIndex:
    """The origins every cell of the grid starts from, before outage, weather and forecast gap admission"""
    window = spec["evaluation_window"]
    return cell_runner.enumerate_origins(window["start"], window["end"], spec["timezone"],
                                         int(spec["origin_step_hours"]))


def window_length_hours(window: str) -> int:
    """Length of a training window label in hours; ValueError for `all`, which has no fixed length."""
    hours = grid.window_hours(window)
    if hours is None:
        raise ValueError("window 'all' has no fixed length; give a length such as 26w")
    return hours


def flagged_hours_in_windows(flags: pd.Series, origins: pd.DatetimeIndex, window_hours: int) -> pd.DataFrame:
    """Per origin: flagged hours in [origin - window_hours, origin) and the window hours the series does not cover.

    `flags` is a boolean series on a UTC hourly index.
    """
    times = pd.DatetimeIndex(flags.index)
    cumulative = [0, *flags.to_numpy(dtype=bool).cumsum()]
    origins_utc = origins.tz_convert("UTC")
    ends = times.searchsorted(origins_utc, side="left")
    starts = times.searchsorted(origins_utc - pd.Timedelta(hours=window_hours), side="left")
    flagged = [cumulative[end] - cumulative[start] for start, end in zip(starts, ends)]
    return pd.DataFrame({"flagged": flagged, "outside": window_hours - (ends - starts)}, index=origins)


def count_for_pair(hourly: pd.DataFrame, community_id: int, target: str, origins: pd.DatetimeIndex, windows,
                   outage_parameters: dict) -> pd.DataFrame:
    """The per-origin table of one (community, target); `hourly` is the output of `load_community_hourly`"""
    series = hourly.set_index(pd.DatetimeIndex(hourly["time"]))
    null_flags = series[target].isna()
    outage_flags = masks.outage_hours(series["reporting_count"], **outage_parameters)
    frames = []
    for window in windows:
        hours = window_length_hours(window)
        nulls = flagged_hours_in_windows(null_flags, origins, hours)
        outages = flagged_hours_in_windows(outage_flags, origins, hours)
        frames.append(pd.DataFrame({
            "community_id": community_id, "target": target, "origin": origins, "window": grid.normalise_window(window),
            "window_hours": hours, "null_hours": nulls["flagged"].to_numpy(),
            "outage_hours": outages["flagged"].to_numpy(),
            "hours_outside_series": nulls["outside"].to_numpy()}))
    return pd.concat(frames, ignore_index=True)[PER_ORIGIN_COLUMNS]


def summarise(per_origin: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per group of `keys`: origin counts, the share of origins with a null or outage hour in the window, the
    largest count and the mean share of such hours (`SUMMARY_COLUMNS`)."""
    frame = per_origin.assign(null_share=per_origin["null_hours"] / per_origin["window_hours"],
                              outage_share=per_origin["outage_hours"] / per_origin["window_hours"],
                              has_null=per_origin["null_hours"] > 0, has_outage=per_origin["outage_hours"] > 0)
    grouped = frame.groupby(keys, sort=False)
    summary = pd.DataFrame({
        "n_origins": grouped.size(),
        "n_origins_with_null": grouped["has_null"].sum(),
        "max_null_hours": grouped["null_hours"].max(),
        "mean_null_share": grouped["null_share"].mean(),
        "n_origins_with_outage": grouped["has_outage"].sum(),
        "max_outage_hours": grouped["outage_hours"].max(),
        "mean_outage_share": grouped["outage_share"].mean(),
    })
    summary["share_of_origins_with_null"] = summary["n_origins_with_null"] / summary["n_origins"]
    summary["share_of_origins_with_outage"] = summary["n_origins_with_outage"] / summary["n_origins"]
    return summary[SUMMARY_COLUMNS].reset_index()


def largest_null_pair_per_target(summary_per_community: pd.DataFrame) -> pd.DataFrame:
    """One row per target: the (community, window) with the largest max_null_hours, ties to the longer window then
    lower community"""
    ordered = summary_per_community.assign(
        window_length=summary_per_community["window"].map(window_length_hours)).sort_values(
        ["target", "max_null_hours", "window_length", "community_id"], ascending=[True, False, False, True])
    return ordered.groupby("target", sort=True).head(1).drop(columns="window_length").reset_index(drop=True)
