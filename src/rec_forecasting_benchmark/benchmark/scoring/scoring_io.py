"""Reading of the stored prediction cells, the MASE denominators and the weather blocks, shared by the scoring
entry points (`score_benchmark.py`, `evaluate_benchmark.py`, `evaluate_families.py`, `stratify_errors.py` and the
modules behind them)."""

import logging
import pathlib

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import scoring

LOGGER = logging.getLogger("benchmark.scoring.scoring_io")

# MASE scale window (local days, inclusive), ending before the paper's first origin; it cancels in every ratio.
DENOMINATOR_WINDOW = ("2024-12-01", "2025-02-27")
SEASONAL_PERIOD_HOURS = 168
TARGETS = ("consumption", "generation")
BLOCK_COLUMN = "weather_block"
STRATUM_COLUMN = "generation_stratum"
DENOMINATOR_COLUMNS = ["community_id", "target", "denominator", "in_sample_mean", "passes_floor"]
QUARANTINE_DIR = "quarantine"
CELL_INDEX_FILE = "cell_index.csv"
RUN_STATUS = "run"
ALIAS_STATUS = "alias"


def resolve_predictions_dir(predictions_dir) -> pathlib.Path:
    """Accept the predictions root or one grid-hash directory under it; never the quarantine."""
    path = pathlib.Path(predictions_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is not a directory")
    if path.name == QUARANTINE_DIR:
        raise ValueError(f"{path} is the quarantine; quarantined cells are never scored")
    if any(path.glob("*.parquet")):
        return path
    candidates = sorted(child for child in path.iterdir() if child.is_dir() and child.name != QUARANTINE_DIR)
    if not candidates:
        raise FileNotFoundError(f"no prediction tables and no grid-hash directory under {path}")
    if len(candidates) > 1:
        raise ValueError(f"{path} holds {len(candidates)} grid-hash directories, so the run to score is "
                         f"ambiguous; pass one of them as --predictions_dir: "
                         f"{[child.name for child in candidates]}")
    LOGGER.info("scoring the grid run %s", candidates[0].name)
    return candidates[0]


def read_indexed_predictions(grid_dir: pathlib.Path, index: pd.DataFrame) -> list[pd.DataFrame]:
    """`cell_index.csv` drives the read: `run` rows are files, `alias` rows are re-labelled copies.

    A weather-free arm runs in the analysis tier only, and its forecast-tier cell exists as an alias of
    the analysis one. Materialising it keeps the common sample complete; the `aliased` flag keeps
    it out of every tier contrast.
    """
    root = grid_dir.parent

    def resolve(value) -> pathlib.Path:
        candidate = pathlib.Path(str(value))
        for base in (root, grid_dir):
            if (base / candidate).is_file():
                return base / candidate
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"{CELL_INDEX_FILE} points at {value}, which is not under {root}")

    unknown = sorted(set(index.status.unique()) - {RUN_STATUS, ALIAS_STATUS})
    if unknown:
        LOGGER.warning("ignoring %d cells with the statuses %s",
                       int(index.status.isin(unknown).sum()), unknown)
    frames, by_cell = [], {}
    for _, row in index[index.status == RUN_STATUS].iterrows():
        path = resolve(row.path)
        if QUARANTINE_DIR in path.parts:
            LOGGER.warning("cell %s lives in the quarantine and is skipped", row.cell_id)
            continue
        frame = pd.read_parquet(path)
        frame[scoring.ALIAS_COLUMN] = False
        by_cell[row.cell_id] = frame
        frames.append(frame)
    aliases = index[index.status == ALIAS_STATUS]
    for _, row in aliases.iterrows():
        source = by_cell.get(row.alias_of)
        if source is None:
            LOGGER.warning("alias %s points at %s, which was not read; skipped", row.cell_id, row.alias_of)
            continue
        alias = source.copy()
        alias["tier"] = row.tier
        alias[scoring.ALIAS_COLUMN] = True
        frames.append(alias)
    LOGGER.info("%d cell tables (%d run, %d alias), %d rows", len(frames), len(by_cell),
                len(frames) - len(by_cell), sum(len(frame) for frame in frames))
    return frames


def select_index_rows(index: pd.DataFrame, arms=None, tiers=None) -> pd.DataFrame:
    """The `cell_index.csv` rows of the given arms and tiers (None keeps all), plus the `run` cells their alias
    rows copy, so an aliased forecast-tier cell is complete even when the analysis tier is not selected."""
    keep = pd.Series(True, index=index.index)
    if arms is not None:
        keep &= index.arm.isin(list(arms))
    if tiers is not None:
        keep &= index.tier.isin(list(tiers))
    alias_sources = set(index.loc[keep & (index.status == ALIAS_STATUS), "alias_of"])
    keep |= index.cell_id.isin(alias_sources) & (index.status == RUN_STATUS)
    return index[keep]


def read_predictions(predictions_dir, arms=None, tiers=None) -> list[pd.DataFrame]:
    """The cell tables of a grid run. With `arms` and/or `tiers`, only the cells of those arms and tiers are read
    (with `cell_index.csv`, before any table is loaded), which bounds the memory of a run on a large grid.

    Args:
        predictions_dir: the predictions root or one grid-hash directory under it (`resolve_predictions_dir`).
        arms: arm names to read; None reads all.
        tiers: weather tiers to read; None reads all.

    Returns:
        One frame per cell with the stored prediction-table columns (`persistence.PREDICTION_COLUMNS`). Read
        through `cell_index.csv`, alias cells come as relabelled copies and every frame carries `aliased`.

    Raises:
        FileNotFoundError: no prediction tables under the directory.
    """
    grid_dir = resolve_predictions_dir(predictions_dir)
    index_path = grid_dir / CELL_INDEX_FILE
    if index_path.is_file():
        return read_indexed_predictions(grid_dir, select_index_rows(pd.read_csv(index_path), arms, tiers))
    LOGGER.warning("no %s under %s; every parquet is read and the declared tiers are taken at face value",
                   CELL_INDEX_FILE, grid_dir)
    paths = sorted(grid_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no prediction tables under {grid_dir}")
    frames = [pd.read_parquet(path) for path in paths]
    if arms is not None:
        frames = [frame[frame.arm.isin(list(arms))] for frame in frames]
    if tiers is not None:
        frames = [frame[frame.tier.isin(list(tiers))] for frame in frames]
    frames = [frame for frame in frames if not frame.empty]
    LOGGER.info("%d cell tables, %d rows", len(frames), sum(len(frame) for frame in frames))
    return frames


def load_block_ids(admitted: pd.DataFrame) -> pd.Series:
    """Weather block id per community_id from the admitted table; raises when the column is absent or all null."""
    if BLOCK_COLUMN in admitted.columns and admitted[BLOCK_COLUMN].notna().any():
        return admitted.set_index("community_id")[BLOCK_COLUMN]
    raise ValueError(
        f"no usable '{BLOCK_COLUMN}' column in the admitted csv. The cluster bootstrap resamples "
        f"weather blocks; one block per community would ignore the spatial correlation and report "
        f"intervals that are too narrow. Rebuild the admitted table with build_admitted_communities.py.")


def load_denominators(community_targets: list[tuple[int, str]], denominators_csv: str | None) -> pd.DataFrame:
    """The frozen denominator table when one is given, else computed from the community series.

    The frozen table is parsed with `float_precision="round_trip"`: the default parser can land one ULP off the
    written value, so a run with frozen denominators would not equal the run that wrote them.

    Args:
        community_targets: the (community_id, target) pairs to compute when no frozen table is given.
        denominators_csv: path of a frozen `denominators.csv`, or None to compute over `DENOMINATOR_WINDOW` from the
            community series of the data root.

    Returns:
        A frame with at least the columns of `DENOMINATOR_COLUMNS`.

    Raises:
        ValueError: the frozen table lacks a column of `DENOMINATOR_COLUMNS`.
    """
    if denominators_csv:
        frame = pd.read_csv(denominators_csv, float_precision="round_trip")
        missing = [column for column in DENOMINATOR_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"{denominators_csv} lacks the columns {missing}")
        return frame
    from rec_forecasting_benchmark.benchmark.run.data_loading import load_community_hourly

    hourly_by_community = {}

    def series(community_id: int, target: str) -> pd.Series:
        if community_id not in hourly_by_community:
            hourly_by_community[community_id] = load_community_hourly(community_id).set_index("time")
        return hourly_by_community[community_id][target]

    return scoring.mase_denominators(series, *DENOMINATOR_WINDOW, m=SEASONAL_PERIOD_HOURS, keys=community_targets)


def reportable_subset(scores: pd.DataFrame, admitted: pd.DataFrame, denominators: pd.DataFrame) -> pd.DataFrame:
    """Floor-passing (community, target) cells, every admitted community, stratum carried as a column.

    The stratum belongs in the table as a factor a reader can split on, not in the sample rule.
    """
    passing = denominators.loc[denominators.passes_floor, ["community_id", "target"]]
    subset = scores.merge(passing, on=["community_id", "target"], how="inner")
    if STRATUM_COLUMN in admitted.columns:
        subset = subset.merge(admitted[["community_id", STRATUM_COLUMN]], on="community_id", how="left")
    return scoring.drop_degenerate_communities(subset)


def denominator_window_relation(origins: pd.Series, window_end: str = DENOMINATOR_WINDOW[1]) -> str:
    """How the denominator window lies against the first scored origin (its local date), for the summary"""
    first_origin = pd.to_datetime(origins, utc=True).min().tz_convert(scoring.LOCAL_TIMEZONE).date()
    relation = ("entirely before" if pd.Timestamp(window_end).date() < first_origin
                else "not entirely before (the scale is partly in sample)")
    return f"{relation} the first scored origin {first_origin}"


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    """`frame` as a Markdown table with values rounded to `digits`; `_empty_` for an empty frame."""
    if frame.empty:
        return "_empty_\n"
    rounded = frame.round(digits).astype(str)
    lines = ["| " + " | ".join(rounded.columns) + " |", "|" + "---|" * len(rounded.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in rounded.itertuples(index=False)]
    return "\n".join(lines) + "\n"
