"""One Parquet per cell (the table scoring reads) and, when a tracking URI is given, one MLflow run per cell.

The tables live in `<predictions_root>/<grid_hash>/<cell_id>.parquet` (`grid.grid_hash`: one directory per grid
definition, evaluation window and device). Tables of different grid definitions, and a smoke run and the
paper grid, never share one directory, and a table at a cell's path whose stored spec hash differs from the
cell's is moved to `<predictions_root>/quarantine/` instead of being overwritten. `cell_index.csv` beside the tables
lists every cell of the run, including the forecast tier cells of weather free arms, which alias the analysis cell.
"""

import fcntl
import json
import logging
import os
import pathlib
import platform
import re
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rec_forecasting_benchmark.benchmark.run.grid import Cell, window_hours
from rec_forecasting_benchmark.benchmark.run.provenance_writer import code_state

LOGGER = logging.getLogger("benchmark.run.persistence")

# `failed`, `retried`, `device` and `model_class` are the row's provenance; `assert_provenance` refuses a
# cell without them.
PREDICTION_COLUMNS = ["origin", "time", "lead_hour", "arm", "tier", "window", "normalisation", "seed",
                      "community_id", "target", "prediction", "truth", "failed", "device", "model_class", "retried"]
PREDICTION_DTYPES = {
    "origin": "datetime64[ns, UTC]", "time": "datetime64[ns, UTC]", "lead_hour": "int16", "arm": "string",
    "tier": "string", "window": "string", "normalisation": "string", "seed": "int16", "community_id": "int32",
    "target": "string", "prediction": "float64", "truth": "float64", "failed": "bool",
    "device": "string", "model_class": "string", "retried": "bool",
}
PROVENANCE_COLUMNS = ["failed", "retried", "device", "model_class"]
PROVENANCE_STRING_COLUMNS = ["device", "model_class"]
PROVENANCE_BOOL_COLUMNS = ["failed", "retried"]
NULL_LIKE_STRINGS = {"", "nan", "none", "null"}
COST_KEYS = ["fit_seconds", "predict_seconds", "device", "n_threads", "n_params_or_estimators", "n_trials",
             "n_fit_rows", "n_failed_origins"]
TUNING_COST_KEYS = ["n_trials", "tuning_source", "tuned_parameters", "tuning_record", "tuning_record_sha256",
                    "tuning_end", "transfer_label"]
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
CELL_INDEX_FILE = "cell_index.csv"
RUN_ENVIRONMENT_FILE = "run_environment.json"
PROVENANCE_PACKAGES = ["torch", "xgboost", "lightgbm", "catboost", "statsmodels",
                       "scikit-learn", "numpy", "pandas", "scipy", "pvlib", "optuna",
                       "transformers", "chronos-forecasting", "tirex-2", "xlstm", "timestral"]
QUARANTINE_DIRECTORY = "quarantine"
METADATA_SPEC_HASH = b"benchmark_spec_hash"
METADATA_CELL = b"benchmark_cell"
METADATA_COST = b"benchmark_cost"
METADATA_SKIPPED = b"benchmark_skipped"
METADATA_CODE = b"benchmark_code"


def cell_directory(root: str | pathlib.Path, directory_hash: str | None = None) -> pathlib.Path:
    """`<root>/<grid hash>`: one directory per grid definition, so a scoring run reads one grid"""
    root = pathlib.Path(root)
    return root if not directory_hash else root / directory_hash


def predictions_path(root: str | pathlib.Path, cell_id: str, directory_hash: str | None = None) -> pathlib.Path:
    """`<root>/<directory_hash>/<cell_id>.parquet`, the prediction table of a cell."""
    return cell_directory(root, directory_hash) / f"{cell_id}.parquet"


def sidecar_path(root: str | pathlib.Path, cell_id: str, directory_hash: str | None = None) -> pathlib.Path:
    """`<root>/<directory_hash>/<cell_id>.json`, the cost record and skipped origins of a cell."""
    return cell_directory(root, directory_hash) / f"{cell_id}.json"


def assert_provenance(frame: pd.DataFrame) -> None:
    """Provenance is mandatory at write time: a missing, null, empty or wrongly typed value is
    refused, never defaulted, because a default (failed=False) makes an unrecorded cell read as a
    healthy one. `failed` and `retried` must be a bool dtype, `device` and `model_class` strings that
    are not empty, `nan`, `none` or `null` (case-insensitive)."""
    if frame.empty:
        return
    for column in PROVENANCE_COLUMNS:
        if column not in frame:
            raise ValueError(f"provenance column '{column}' is missing")
        if frame[column].isna().any():
            raise ValueError(f"provenance column '{column}' has null values")
        if column in PROVENANCE_BOOL_COLUMNS and not pd.api.types.is_bool_dtype(frame[column]):
            raise ValueError(f"provenance column '{column}' must be a bool dtype, not {frame[column].dtype}")
        if column in PROVENANCE_STRING_COLUMNS:
            if not frame[column].map(lambda value: isinstance(value, str)).all():
                raise ValueError(f"provenance column '{column}' must hold strings only")
            if frame[column].str.strip().str.lower().isin(NULL_LIKE_STRINGS).any():
                raise ValueError(f"provenance column '{column}' has empty or null-like strings")


def conform_predictions(predictions: pd.DataFrame, require_provenance: bool = True) -> pd.DataFrame:
    """The fixed column set in a fixed order and dtype, also for a cell without a single scored origin.

    With `require_provenance` (the write path) the provenance is asserted first. Without it (the read
    path of a table written without provenance columns) a missing provenance column becomes missing
    values (`boolean`/`string` with `pd.NA`) and a warning names it; a missing bool never turns into
    True or False.
    """
    if require_provenance:
        assert_provenance(predictions)
    else:
        missing = [column for column in PROVENANCE_COLUMNS if column not in predictions]
        if missing:
            message = f"table carries no provenance column(s) {missing}, filled with missing values"
            LOGGER.warning(message)
            warnings.warn(message, UserWarning, stacklevel=2)
    columns = {}
    for column in PREDICTION_COLUMNS:
        if column in predictions:
            columns[column] = predictions[column]
        elif column in PROVENANCE_BOOL_COLUMNS and not require_provenance:
            columns[column] = pd.Series(pd.NA, index=predictions.index, dtype="boolean")
        elif column in PROVENANCE_STRING_COLUMNS and not require_provenance:
            columns[column] = pd.Series(pd.NA, index=predictions.index, dtype="string")
        else:
            columns[column] = pd.Series(dtype="object")
    frame = pd.DataFrame(columns)
    for column, dtype in PREDICTION_DTYPES.items():
        if dtype.startswith("datetime64"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        elif dtype == "bool":
            if not require_provenance and frame[column].isna().any():
                frame[column] = frame[column].astype("boolean")
            else:
                frame[column] = frame[column].astype(bool)
        else:
            frame[column] = frame[column].astype(dtype)
    return frame


def stored_hash(path: pathlib.Path) -> str:
    """The spec hash stored in a cell table's Parquet metadata; empty string if it carries none."""
    metadata = pq.read_schema(path).metadata or {}
    return metadata.get(METADATA_SPEC_HASH, b"").decode()


def quarantine_stale(root: str | pathlib.Path, cell_id: str, spec_hash: str,
                     directory_hash: str | None = None) -> pathlib.Path | None:
    """A table at the cell's path whose cell hash differs is moved aside, never overwritten"""
    path = predictions_path(root, cell_id, directory_hash or spec_hash)
    if not path.exists():
        return None
    existing = stored_hash(path)
    if existing == spec_hash:
        return None
    target_directory = pathlib.Path(root) / QUARANTINE_DIRECTORY
    target_directory.mkdir(parents=True, exist_ok=True)
    target = target_directory / f"{cell_id}.{existing or 'nohash'}.{int(time.time())}.parquet"
    path.rename(target)
    LOGGER.warning("%s: existing table carries spec hash '%s' instead of '%s', moved to %s",
                   cell_id, existing, spec_hash, target)
    return target


def assert_tuning_provenance(cost: dict) -> None:
    """Checks the tuning keys of a tuned cell's cost record before it is written.

    Raises:
        ValueError: a key of `TUNING_COST_KEYS` is missing or None, `tuning_record_sha256` is not 64 lowercase
            hex characters, or the cell was not fitted on the record's tuned window
            (`assert_fitted_on_tuned_window`).
    """
    missing = [key for key in TUNING_COST_KEYS if cost.get(key) is None]
    if missing:
        raise ValueError(f"tuned cell without tuning provenance, missing or null in the cost record: {missing}")
    record_sha256 = cost["tuning_record_sha256"]
    if not isinstance(record_sha256, str) or not SHA256_HEX.fullmatch(record_sha256):
        raise ValueError(f"tuning_record_sha256 in the cost record must be 64 lowercase hex characters, "
                         f"got {record_sha256!r}")
    tuned_window = cost["tuned_parameters"].get("window")
    if tuned_window is not None:
        assert_fitted_on_tuned_window(cost, tuned_window)


def assert_fitted_on_tuned_window(cost: dict, tuned_window: str) -> None:
    """A tuned cell is fitted on the window its record carries: the hours of `window_length` equal the hours of
    the tuned window and no fit used more rows than the window holds. Labels other than <n>w, <n>d, <n>h and all
    (a named level such as `cp`) cannot be turned into hours and are refused with a message saying so"""
    fitted_length = cost.get("window_length")
    try:
        tuned_hours = window_hours(tuned_window)
        fitted_hours = window_hours(fitted_length) if fitted_length is not None else None
    except ValueError as error:
        raise ValueError(f"tuned cell: window labels are compared in hours and only <n>w, <n>d, <n>h or all are "
                         f"understood, got tuned window {tuned_window!r} and fitted window {fitted_length!r} "
                         f"({error})") from error
    if fitted_length is None or fitted_hours != tuned_hours:
        raise ValueError(f"tuned cell fitted on window {fitted_length!r} although its record carries "
                         f"{tuned_window!r}")
    n_fit_rows = cost.get("n_fit_rows")
    if tuned_hours is not None and n_fit_rows is not None and n_fit_rows > tuned_hours:
        raise ValueError(f"tuned cell fitted on {n_fit_rows} rows, more than the {tuned_hours} h of its tuned "
                         f"window {tuned_window!r}")


def assert_code_state(code: dict) -> None:
    """Refuses a code state without a non-empty `git_commit` string or a bool `git_dirty` (ValueError)."""
    commit, dirty = code.get("git_commit"), code.get("git_dirty")
    if not isinstance(commit, str) or not commit.strip():
        raise ValueError(f"cell without code provenance: git_commit is {commit!r} (no git, or a copied tree)")
    if not isinstance(dirty, bool):
        raise ValueError(f"cell without code provenance: git_dirty is {dirty!r}")


def write_cell(root: str | pathlib.Path, cell: Cell, predictions: pd.DataFrame, cost: dict,
               skipped_counts: dict[str, int], spec_hash: str,
               skipped_origins: list[tuple[pd.Timestamp, str]] | None = None,
               directory_hash: str | None = None, require_tuning_provenance: bool = False) -> pathlib.Path:
    """`spec_hash` is the cell's own hash and goes into the table's metadata; `directory_hash` names
    the predictions directory and defaults to it; `require_tuning_provenance` refuses a cost record lacking a
    key of `TUNING_COST_KEYS`. Every refusal (row provenance of `assert_provenance`, tuning keys, a code
    state without commit or dirty flag) happens before the directory is created and before a stale cell
    is quarantined, so a refused write leaves an existing cell where it is.

    Args:
        root: predictions root (the grid's `predictions_root` or `--predictions_dir`).
        predictions: the cell's rows with the columns of `PREDICTION_COLUMNS` (`origin`, `time` UTC).
        cost: cost record; stored in the Parquet metadata and the JSON sidecar.
        skipped_counts: number of skipped origins per reason.
        skipped_origins: `(origin, reason)` pairs, written to the sidecar.

    Returns:
        Path of the written Parquet table, `<root>/<directory_hash>/<cell_id>.parquet`; the sidecar
        `<cell_id>.json` is written beside it.

    Raises:
        ValueError: missing or invalid row provenance, tuning provenance or code state.
    """
    if require_tuning_provenance:
        assert_tuning_provenance(cost)
    conformed = conform_predictions(predictions)
    code = code_state()
    assert_code_state(code)
    directory_hash = directory_hash or spec_hash
    directory = cell_directory(root, directory_hash)
    directory.mkdir(parents=True, exist_ok=True)
    quarantine_stale(root, cell.cell_id, spec_hash, directory_hash)
    table = pa.Table.from_pandas(conformed, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[METADATA_SPEC_HASH] = spec_hash.encode()
    metadata[METADATA_CELL] = json.dumps(cell.as_dict()).encode()
    metadata[METADATA_COST] = json.dumps(cost, default=str).encode()
    metadata[METADATA_SKIPPED] = json.dumps(skipped_counts).encode()
    metadata[METADATA_CODE] = json.dumps(code).encode()
    path = predictions_path(root, cell.cell_id, directory_hash)
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")
    sidecar = dict(cell=cell.as_dict(), cell_id=cell.cell_id, spec_hash=spec_hash, cost=cost, code=code,
                   skipped_counts=skipped_counts, n_rows=len(table),
                   skipped_origins=[(str(origin), reason) for origin, reason in (skipped_origins or [])])
    sidecar_path(root, cell.cell_id, directory_hash).write_text(json.dumps(sidecar, indent=2, default=str))
    LOGGER.info("%s: %d rows written to %s", cell.cell_id, len(table), path)
    return path


def read_cell(path: str | pathlib.Path) -> tuple[pd.DataFrame, dict]:
    """Reads one cell table.

    Returns:
        The rows conformed to `PREDICTION_COLUMNS` (a table written without the provenance columns gets them
        as missing values, never as False), and the metadata: `spec_hash`, `cell`, `cost`, `skipped_counts`,
        `code` (None if absent).
    """
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    info = dict(
        spec_hash=metadata.get(METADATA_SPEC_HASH, b"").decode(),
        cell=json.loads(metadata.get(METADATA_CELL, b"{}")),
        cost=json.loads(metadata.get(METADATA_COST, b"{}")),
        skipped_counts=json.loads(metadata.get(METADATA_SKIPPED, b"{}")),
        code=json.loads(metadata[METADATA_CODE]) if METADATA_CODE in metadata else None,
    )
    return conform_predictions(table.to_pandas(), require_provenance=False), info


def cell_is_complete(root: str | pathlib.Path, cell_id: str, spec_hash: str,
                     directory_hash: str | None = None) -> bool:
    """Whether the cell's table exists and carries `spec_hash`, so a rerun can skip it."""
    path = predictions_path(root, cell_id, directory_hash or spec_hash)
    return path.exists() and stored_hash(path) == spec_hash


def write_cell_index(root: str | pathlib.Path, directory_hash: str, records: list[dict],
                     merge: bool = True) -> pathlib.Path:
    """`cell_id -> table or alias`: scoring reads an alias cell from the analysis cell it points to

    Merged with whatever the directory already holds and keyed by `cell_id`, because a grid is run
    package by package with `--only` and may be resumed after a crash. An overwriting write would leave
    scoring with an index of the last invocation only and narrow the sample to the arms of that
    package. `merge=False` rebuilds the index from these records alone.

    The read-modify-write is held under an exclusive lock on a sidecar and published with
    `os.replace`, because several grid processes can share one predictions root: without the lock
    concurrent writers lose rows, and a reader could catch a half-written file.
    """
    directory = cell_directory(root, directory_hash)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CELL_INDEX_FILE
    lock_path = directory / f"{CELL_INDEX_FILE}.lock"

    with open(lock_path, "w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            frame = pd.DataFrame(records)
            if merge and path.exists():
                known = pd.read_csv(path)
                if len(known):
                    frame = pd.concat([known[~known.cell_id.isin(frame.cell_id)], frame],
                                      ignore_index=True)
                frame = frame.sort_values("cell_id", kind="stable").reset_index(drop=True)
            temporary = directory / f"{CELL_INDEX_FILE}.{os.getpid()}.tmp"
            frame.to_csv(temporary, index=False)
            os.replace(temporary, path)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    LOGGER.info("cell index with %d rows written to %s", len(frame), path)
    return path


def write_run_environment(root: str | pathlib.Path, directory_hash: str,
                         extra: dict | None = None) -> pathlib.Path:
    """What produced the tables in this directory: interpreter, machine, commit, library versions.

    Every run of a grid directory rewrites it and appends the environment it replaces to
    `previous_environments`, so the commit and library versions of every earlier run stay recorded; a
    change of library versions is logged as a warning.
    """
    import importlib.metadata as metadata

    versions = {}
    for package in PROVENANCE_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None

    def git(*arguments: str) -> str | None:
        try:
            return subprocess.run(["git", *arguments], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    environment = {
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "grid_hash": directory_hash,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "packages": versions,
        **(extra or {}),
    }
    directory = cell_directory(root, directory_hash)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / RUN_ENVIRONMENT_FILE
    lock_path = directory / f"{RUN_ENVIRONMENT_FILE}.lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            previous = json.loads(path.read_text()) if path.exists() else None
            if previous and previous.get("packages") != versions:
                LOGGER.warning("the library versions of this grid directory changed since %s: %s",
                               previous.get("written_at"),
                               {name: (previous["packages"].get(name), versions[name])
                                for name in versions if previous["packages"].get(name) != versions[name]})
            if previous:
                earlier = previous.pop("previous_environments", None) or []
                environment["previous_environments"] = earlier + [previous]
            temporary = directory / f"{RUN_ENVIRONMENT_FILE}.{os.getpid()}.tmp"
            temporary.write_text(json.dumps(environment, indent=2) + "\n")
            os.replace(temporary, path)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    LOGGER.info("run environment written to %s, git %s%s", path,
                (environment["git_commit"] or "unknown")[:12], " (dirty)" if environment["git_dirty"] else "")
    return path


def log_cell_to_mlflow(tracking_uri: str, experiment_name: str, cell: Cell, cost: dict,
                       skipped_counts: dict[str, int], parquet_path: pathlib.Path, spec_hash: str,
                       extra_tags: dict | None = None) -> str:
    """One run per cell: identity as tags, cost as params and metrics, the Parquet as artifact"""
    import mlflow
    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient

    # the server's mlflow-artifacts URIs resolve against the global tracking URI, not the client's
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(experiment_name)
    tags = {**cell.as_dict(), "cell_id": cell.cell_id, "spec_hash": spec_hash, **(extra_tags or {})}
    run = client.create_run(experiment_id, run_name=cell.cell_id,
                            tags={key: str(value) for key, value in tags.items()})
    run_id = run.info.run_id
    timestamp_ms = int(time.time() * 1000)
    metric_values = {key: value for key, value in cost.items() if isinstance(value, (int, float))
                     and not isinstance(value, bool)}
    metric_values.update({f"skipped_{reason}": count for reason, count in skipped_counts.items()})
    metrics = [Metric(key, float(value), timestamp_ms, 0) for key, value in metric_values.items()]
    params = [Param(key, str(cost.get(key))) for key in COST_KEYS] + [
        Param("refit", str(cost.get("refit"))),
        Param("normalisation", str(cost.get("normalisation"))),
        Param("window_length", str(cost.get("window_length"))),
        Param("forecast_gap_rule_applied", str(cost.get("forecast_gap_rule_applied"))),
        Param("predictions_file", str(parquet_path)),
    ]
    client.log_batch(run_id, metrics=metrics, params=params, tags=[RunTag("benchmark_stage", "grid")])
    client.log_artifact(run_id, str(parquet_path), artifact_path="predictions")
    client.set_terminated(run_id)
    LOGGER.info("%s: mlflow run %s in experiment '%s' at %s", cell.cell_id, run_id, experiment_name, tracking_uri)
    return run_id
