"""Reading the cells of a chosen set of communities and the common start of an evaluation.

New cells may be written into the grid directory while an evaluation runs, so the evaluation names
its communities and rejects any of them that is not complete, instead of scoring whatever is on disk.
"""

import logging
import pathlib

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import scoring

LOGGER = logging.getLogger("benchmark.scoring.evaluation_io")

RUN_STATUS = "run"
ALIAS_STATUS = "alias"
LOCAL_TIMEZONE = "Europe/Vienna"
TARGETS = ("consumption", "generation")
AUTO_START = "auto"
NO_START = "none"
QUARANTINE_DIR = "quarantine"
# The sample subdirectory the downstream entry points read:
# `evaluate_benchmark.py --output_dir <scores_dir>/<target>/common_origins`.
COMMON_ORIGINS_SAMPLE = "common_origins"


class CommunityCoverageError(ValueError):
    """A requested community is unknown or lacks cells of the expected role"""


def parse_communities(text: str) -> list[int]:
    """Community ids of a comma-separated `--communities` value; raises on an empty list, a non-integer or a
    duplicate."""
    try:
        communities = [int(token) for token in text.split(",") if token.strip()]
    except ValueError as error:
        raise ValueError(f"--communities must be a comma-separated list of community ids, got {text!r}") from error
    if not communities:
        raise ValueError("--communities names no community")
    if len(set(communities)) != len(communities):
        raise ValueError(f"--communities lists a community twice: {text!r}")
    return communities


def select_community_cells(index: pd.DataFrame, communities: list[int], arms: list[str], tiers: list[str],
                           roster_window: str, normalisation: str, grid_dir: pathlib.Path,
                           targets: list[str] | None = None, control_arm: str | None = None,
                           control_window: str | None = None,
                           arm_windows: dict[str, str] | None = None) -> pd.DataFrame:
    """The `cell_index.csv` rows to read, after checking each community holds every expected cell.

    Expected: every arm of `arms` x target of `targets` (both targets when None) x tier of `tiers`
    at the roster window (and the normalisation level when the index carries one), as a `run` row
    whose table exists or as an `alias` row of such a cell. Returned is `filter_index(...)` of the
    communities' rows: only the requested arms, tiers, targets, roster window and normalisation
    (plus the `run` rows the kept aliases point at); other windows, normalisations, arms and
    non-`run`/`alias` statuses are never read.

    With `control_arm` and a `control_window` other than `roster_window`, the control arm is expected
    and read at `control_window` only and every other arm at `roster_window` only. `arm_windows`
    (arm -> window) moves further arms to their own window in the same way; the control arm is
    refused there, `control_window` is its setting.

    Raises:
        CommunityCoverageError: a community that is not in the index, or that lacks an expected cell or whose
            cell table is not readable.
        ValueError: an invalid `arm_windows` mapping (`arm_window_mapping`).
    """
    targets = list(TARGETS if targets is None else targets)
    window_of_arm = arm_window_mapping(arms, roster_window, control_arm, control_window, arm_windows)
    split_windows = bool(window_of_arm)
    windows_read = sorted({roster_window, *window_of_arm.values()})
    unknown = sorted(set(communities) - set(index.community_id.unique()))
    if unknown:
        raise CommunityCoverageError(f"communities {unknown} are not in the cell index of {grid_dir}")
    selected = index[index.community_id.isin(communities)]
    roster = selected[selected.window == roster_window]
    if split_windows:
        roster = selected[_in_own_window(selected, window_of_arm, roster_window)]
    if "normalisation" in roster.columns:
        roster = roster[roster.normalisation == normalisation]
    run_ids = set(selected.loc[selected.status == RUN_STATUS, "cell_id"])
    problems = []
    for community_id in communities:
        own = roster[roster.community_id == community_id]
        have = {(row.target, row.arm, row.tier): row for row in own.itertuples() if row.status in
                (RUN_STATUS, ALIAS_STATUS)}
        missing = [(target, arm, tier) for target in targets for arm in arms for tier in tiers
                   if (target, arm, tier) not in have]
        unreadable = [key for key, row in have.items()
                      if (row.status == RUN_STATUS and not _table_exists(grid_dir, row.path))
                      or (row.status == ALIAS_STATUS and row.alias_of not in run_ids)]
        if missing or unreadable:
            problems.append(f"community {community_id}: {len(missing)} expected cells missing {missing[:4]}, "
                            f"{len(unreadable)} not readable {unreadable[:4]}")
    if problems:
        raise CommunityCoverageError("incomplete communities (a half-written community is never scored): "
                                     + "; ".join(problems))
    if not split_windows:
        return filter_index(selected, communities, arms, tiers, [roster_window], [normalisation], targets)
    kept = filter_index(selected, communities, arms, tiers, windows_read, [normalisation], targets)
    return kept[_in_own_window(kept, window_of_arm, roster_window)]


def arm_window_mapping(arms: list[str], roster_window: str, control_arm: str | None = None,
                       control_window: str | None = None, arm_windows: dict[str, str] | None = None) -> dict[str, str]:
    """arm -> the window it is read at, for the arms whose window is not `roster_window`; {} when none differs."""
    arm_windows = dict(arm_windows or {})
    if control_arm is not None and control_arm in arm_windows:
        raise ValueError(f"the control arm {control_arm!r} takes its window from --control_window, not --arm_window")
    outside = sorted(set(arm_windows) - set(arms))
    if outside:
        raise ValueError(f"--arm_window names arms {outside} that are not in --arms {arms}")
    mapping = dict(arm_windows)
    if control_arm is not None and control_window not in (None, roster_window):
        mapping[control_arm] = control_window
    return {arm: window for arm, window in mapping.items() if window != roster_window}


def _in_own_window(rows: pd.DataFrame, window_of_arm: dict[str, str], roster_window: str) -> pd.Series:
    own_window = rows.arm.map(window_of_arm).fillna(roster_window)
    return rows.window == own_window


def align_arm_windows(frames: list[pd.DataFrame], window_of_arm: dict[str, str],
                      roster_window: str) -> list[pd.DataFrame]:
    """Label the cells of arms read at another window with the roster window so one common sample spans all arms.

    The window only keys the sample; the training window each arm really used is in the provenance
    sidecar (`arm_windows`, `control_window`, `roster_window`). Frames of arms at the roster window are returned as is.
    """
    if not window_of_arm:
        return frames
    return [frame.assign(window=roster_window) if len(frame) and frame.arm.iloc[0] in window_of_arm
            and (frame.arm == frame.arm.iloc[0]).all() else frame for frame in frames]


def filter_index(index: pd.DataFrame, communities: list[int], arms: list[str], tiers: list[str],
                 windows: list[str], normalisations: list[str], targets: list[str] | None = None) -> pd.DataFrame:
    """`run` and `alias` rows matching every filter, in index order.

    The `run` rows the kept aliases point at (`alias_of`) are added even when their tier is not
    requested, so an alias can be materialised. Every other status (`cell_failed`, ...) is dropped.
    The normalisation filter applies only when the index carries a `normalisation` column.
    """
    readable = index[index.status.isin([RUN_STATUS, ALIAS_STATUS])]
    keep = (readable.community_id.isin(communities) & readable.arm.isin(arms) & readable.tier.isin(tiers)
            & readable.window.isin(windows))
    if "normalisation" in readable.columns:
        keep &= readable.normalisation.isin(normalisations)
    if targets is not None:
        keep &= readable.target.isin(targets)
    kept = readable[keep]
    source_ids = set(kept.loc[kept.status == ALIAS_STATUS, "alias_of"].dropna())
    sources = (readable.status == RUN_STATUS) & readable.cell_id.isin(source_ids)
    return readable[keep | sources]


def read_indexed_statistics(grid_dir: pathlib.Path, index_rows: pd.DataFrame, frame_filter=None) -> pd.DataFrame:
    """`scoring.origin_statistics` of the cells of `index_rows`, reading one table at a time.

    Equal to `origin_statistics(scoring_io.read_indexed_predictions(grid_dir, index_rows))`
    without holding hourly rows of more than one cell. An `alias` row reuses the statistics of its
    source with the tier relabelled and `aliased=True`. `frame_filter`, when given, maps each cell's hourly table to
    the rows that are scored (the night-mask measurement, `benchmark/scoring/night_mask.py`); it is None everywhere
    else.
    """
    grid_dir = pathlib.Path(grid_dir)
    by_cell, parts = {}, []
    for row in index_rows[index_rows.status == RUN_STATUS].itertuples():
        path = _resolve_table(grid_dir, row.path)
        if QUARANTINE_DIR in path.parts:
            LOGGER.warning("cell %s lives in the quarantine and is skipped", row.cell_id)
            continue
        frame = pd.read_parquet(path)
        if frame_filter is not None:
            frame = frame_filter(frame)
        frame[scoring.ALIAS_COLUMN] = False
        by_cell[row.cell_id] = scoring.origin_statistics([frame])
        parts.append(by_cell[row.cell_id])
    for row in index_rows[index_rows.status == ALIAS_STATUS].itertuples():
        source = by_cell.get(row.alias_of)
        if source is None:
            LOGGER.warning("alias %s points at %s, which was not read; skipped", row.cell_id, row.alias_of)
            continue
        parts.append(source.assign(tier=row.tier, **{scoring.ALIAS_COLUMN: True}))
    if not parts:
        return scoring.origin_statistics([])
    statistics = pd.concat(parts, ignore_index=True)
    keys = scoring.cell_keys(statistics) + ["origin", "lead_day"]
    return statistics.sort_values(keys, kind="stable").reset_index(drop=True)


def _resolve_table(grid_dir: pathlib.Path, value) -> pathlib.Path:
    candidate = pathlib.Path(str(value))
    for base in (grid_dir.parent, grid_dir):
        if (base / candidate).is_file():
            return base / candidate
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"cell_index.csv points at {value}, which is not under {grid_dir.parent}")


def _table_exists(grid_dir: pathlib.Path, value) -> bool:
    candidate = pathlib.Path(str(value))
    return any((base / candidate).is_file() for base in (grid_dir.parent, grid_dir)) or candidate.is_file()


def resolve_common_start(setting: str, frames: list[pd.DataFrame], control_arm: str, window: str | None = None,
                         normalisation: str | None = None):
    """`none` -> None; `auto` -> the latest first origin of the control arm's cells; a date -> 00:00 Vienna, in UTC

    With `window` (and `normalisation`, when the frames carry that column) given, `auto` counts only
    control cells of that window and normalisation; without them, every control cell counts.

    Returns:
        None, or a UTC timestamp (a date without time zone is read as 00:00 Europe/Vienna).

    Raises:
        ValueError: `auto` without a control cell, or a setting that is neither `none`, `auto` nor a date.
    """
    if setting == NO_START:
        return None
    if setting == AUTO_START:
        firsts = [frame.origin.min() for frame in frames if len(frame) and (frame.arm == control_arm).all()
                  and _matches(frame, "window", window) and _matches(frame, "normalisation", normalisation)]
        if not firsts:
            raise ValueError(f"no cell of the control arm {control_arm!r} to take the common start from")
        return max(firsts)
    try:
        start = pd.Timestamp(setting)
    except ValueError as error:
        raise ValueError(f"--common_start must be none, auto or a date, got {setting!r}") from error
    if start.tzinfo is None:
        start = start.tz_localize(LOCAL_TIMEZONE)
    return start.tz_convert("UTC")


def _matches(frame: pd.DataFrame, column: str, value: str | None) -> bool:
    return value is None or column not in frame.columns or bool((frame[column] == value).all())


def restrict_to_start(frames: list[pd.DataFrame], start) -> list[pd.DataFrame]:
    """Origins before `start` leave every cell alike; a cell left empty is dropped"""
    if start is None:
        return frames
    kept = [frame[frame.origin >= start] for frame in frames]
    return [frame for frame in kept if len(frame)]


def exclude_origins(frames: list[pd.DataFrame], excluded: pd.DataFrame) -> list[pd.DataFrame]:
    """Drop the (community_id, origin) pairs listed in `excluded` from every cell alike; a cell left empty is dropped.

    `excluded` needs `community_id` and `origin` (tz-aware or UTC string). Used for sensitivity runs that leave out
    origins with a known input defect, so every arm loses the same origins.
    """
    if excluded is None or excluded.empty:
        return frames
    origins = pd.to_datetime(excluded["origin"], utc=True)
    keys = pd.MultiIndex.from_arrays([excluded["community_id"].astype(int), origins])
    kept = []
    for frame in frames:
        frame_keys = pd.MultiIndex.from_arrays([frame["community_id"].astype(int),
                                                pd.to_datetime(frame["origin"], utc=True)])
        kept.append(frame[~frame_keys.isin(keys)])
    return [frame for frame in kept if len(frame)]
