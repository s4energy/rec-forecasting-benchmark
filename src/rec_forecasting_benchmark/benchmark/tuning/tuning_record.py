"""Study record, journal ownership, journal repair and the per-origin cache of the tuner.

Journal ownership. The Optuna symlink lock carries no PID (`JournalFileSymlinkLock` in
`optuna/storages/journal/_file.py`, optuna 4.2.1 as pinned in `pyproject.toml`): a writer killed inside `append_logs`
leaves `<journal>.lock` behind and every later process spins on it forever. `acquire_study_ownership` takes
`fcntl.flock` on `<journal>.owner`; the kernel releases it when the owner dies, so while it is held a `<journal>.lock`
on disk is stale by construction and is removed (counted in `Ownership.n_stale_locks_removed`). Every process that
opens a journal (study, evaluation, debugging), read-only readers included, takes this flock first.
`tuning_pilot` and `tuning_transfer` read only records, never journals. `TimeoutSymlinkLock` is the
`JournalFileSymlinkLock` with a timeout, so a lock that is not stale cannot hang a process either.

A journal that ends without a newline is a write cut off by a kill: `repair_journal_tail` quarantines the
tail (never deletes it) and truncates. Optuna would skip such a line on load and corrupt the file with the
next append (`JournalFileBackend.read_logs`). A complete line that does not decode is never repaired.
"""

import base64
import errno
import fcntl
import hashlib
import io
import json
import os
import pathlib
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
import pyarrow as pa
import pyarrow.ipc

from optuna.storages.journal import JournalFileSymlinkLock

RECORD_SCHEMA = "tuning_study_record/1"
UNMEASURED_DEVICE = "unmeasured"
OWNER_SUFFIX = ".owner"
LOCK_SUFFIX = ".lock"
POLL_SECONDS = 0.05

REQUIRED_KEYS = (
    "schema", "study_name", "arm", "target", "stage", "community_id", "replicate", "git_commit", "git_dirty", "git_tag",
    "device", "model_class", "seed", "config", "tuning_end", "rule_sha256", "search_origins", "input_sha256",
    "n_trials_completed", "n_trials_failed", "n_resumes", "n_interrupted", "n_stale_locks_removed",
    "journal_tail_repairs", "trials", "default_row", "winner", "fixed_features", "peak_rss_mb",
    "written_at")
NESTED_REQUIRED_KEYS = dict(
    seed=("sampler", "model", "per_trial"),
    config=("space_sha256", "space_section", "base_config_sha256"),
    default_row=("objective", "source_cells_sha256", "failed"),
    winner=("source", "trial_number", "params", "x_features", "objective", "default_objective"))
TRIAL_REQUIRED_KEYS = ("number", "params", "objective", "state", "n_failed_origins", "device", "fit_seconds",
                       "predict_seconds", "staged_objectives")
WINNER_SOURCES = ("trial", "default", "fs_winner")
STAGES = ("fs", "hp")
NULLABLE_PATH_PATTERNS = (
    ("fixed_features",), ("git_tag",), ("winner", "trial_number"),
    ("trials", "*", "objective"), ("trials", "*", "staged_objectives"))
NULLABLE_SUBTREES = (("trials", "*", "params"), ("winner", "params"), ("trials", "*", "staged_objectives"))


class JournalCorrupt(RuntimeError):
    """A complete journal line does not decode as JSON; the journal is not repaired automatically."""
    pass


def utc_stamp() -> str:
    """Current UTC time as a compact sortable stamp, e.g. `20250101T120000123456Z`."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def file_sha256(path) -> str:
    """Hex sha256 of the file content, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def study_name(arm: str, target: str, stage: str, community_id: int, replicate: int) -> str:
    """Optuna study name `<arm>_<target>_<stage>_community<id>_r<replicate>`."""
    return f"{arm}_{target}_{stage}_community{community_id}_r{replicate}"


def path_matches(path: tuple, pattern: tuple) -> bool:
    """True if `path` has the length of `pattern` and matches it element-wise; `"*"` matches any list index."""
    return len(path) == len(pattern) and all(
        isinstance(got, int) if want == "*" else want == got for want, got in zip(pattern, path))


def null_may_sit_at(path: tuple) -> bool:
    """True if a record may hold null at `path`: a listed nullable path or anywhere below a nullable subtree."""
    if any(path_matches(path, pattern) for pattern in NULLABLE_PATH_PATTERNS):
        return True
    return any(len(path) > len(subtree) and path_matches(path[:len(subtree)], subtree)
               for subtree in NULLABLE_SUBTREES)


def find_disallowed_nulls(node, path: tuple = ()) -> list[str]:
    """Dotted paths of every null in `node` (a parsed record) that `null_may_sit_at` does not allow."""
    if node is None:
        return [] if null_may_sit_at(path) else [".".join(str(part) for part in path)]
    if isinstance(node, dict):
        children = node.items()
    elif isinstance(node, list):
        children = enumerate(node)
    else:
        return []
    found: list[str] = []
    for part, child in children:
        found.extend(find_disallowed_nulls(child, path + (part,)))
    return found


def validate_record(record: dict) -> None:
    """Checks a tuning study record against `RECORD_SCHEMA`.

    Checks the required keys (top level, nested and per trial), the allowed nulls, the stage (`fs` studies carry
    no `fixed_features`, `hp` studies do), a measured device, the winner source and its `trial_number`, and that a
    trial's objective is null exactly when the trial failed.

    Raises:
        ValueError: the first violation found, naming the key.
    """
    missing = [key for key in REQUIRED_KEYS if key not in record]
    if missing:
        raise ValueError(f"study record lacks keys {missing}")
    if record["schema"] != RECORD_SCHEMA:
        raise ValueError(f"study record schema {record['schema']!r}, expected {RECORD_SCHEMA!r}")
    if record["stage"] not in STAGES:
        raise ValueError(f"study record stage {record['stage']!r} not in {STAGES}")

    disallowed = find_disallowed_nulls(record)
    if disallowed:
        raise ValueError(f"study record holds null where it may not be: {disallowed}")
    if record["stage"] == "hp" and record["fixed_features"] is None:
        raise ValueError("study record: an hp study carries fixed_features, never null")
    if record["stage"] == "fs" and record["fixed_features"] is not None:
        raise ValueError("study record: an fs study has fixed_features null, only an hp study carries them")
    if not isinstance(record["device"], str) or not record["device"] or record["device"] == UNMEASURED_DEVICE:
        raise ValueError("study record: device must be one measured non-empty value")

    for key, members in NESTED_REQUIRED_KEYS.items():
        container = record[key]
        if container is None:
            continue
        if not isinstance(container, dict):
            raise ValueError(f"study record key {key!r} must be an object")
        missing = [member for member in members if member not in container]
        if missing:
            raise ValueError(f"study record {key} lacks keys {missing}")
        nullable_members = {"trial_number"} if key == "winner" else set()
        for member in members:
            if container[member] is None and member not in nullable_members:
                raise ValueError(f"study record {key}.{member} is null and may not be")

    winner = record["winner"]
    if winner["source"] not in WINNER_SOURCES:
        raise ValueError(f"study record winner.source {winner['source']!r} not in {WINNER_SOURCES}")
    if winner["source"] == "fs_winner" and record["stage"] != "hp":
        raise ValueError("study record winner.source 'fs_winner' belongs to an hp study only")
    if (winner["trial_number"] is None) != (winner["source"] in ("default", "fs_winner")):
        raise ValueError("study record winner.trial_number is null if and only if winner.source is default "
                         "or fs_winner")

    for position, trial in enumerate(record["trials"]):
        missing = [key for key in TRIAL_REQUIRED_KEYS if key not in trial]
        if missing:
            raise ValueError(f"study record trials[{position}] lacks keys {missing}")
        for key in TRIAL_REQUIRED_KEYS:
            if trial[key] is None and key not in ("objective", "staged_objectives"):
                raise ValueError(f"study record trials[{position}].{key} is null and may not be")
        if (trial["objective"] is None) != (trial["state"] == "FAIL"):
            raise ValueError(f"study record trials[{position}].objective is null if and only if the state is FAIL")
        if trial["device"] == UNMEASURED_DEVICE and not (
                trial["state"] == "FAIL" and trial["n_failed_origins"] == len(record["search_origins"])):
            raise ValueError(f"study record trials[{position}].device is '{UNMEASURED_DEVICE}': the marker belongs "
                             "to a FAIL trial that failed at every search origin and so was never fitted")


def write_tuning_record(path, outcome: dict, provenance: dict) -> dict:
    """Merges `outcome` and `provenance` into one record, validates it and writes it atomically as JSON.

    Args:
        outcome: study results (trials, winner, counts); its keys must not overlap with `provenance`.
        provenance: code state, seeds, config and input hashes of the study.

    Returns:
        The written record, with `schema` and `written_at` (UTC, ISO 8601) filled in when absent.

    Raises:
        ValueError: overlapping keys, or a record that fails `validate_record`.
    """
    overlap = sorted(set(outcome) & set(provenance))
    if overlap:
        raise ValueError(f"outcome and provenance both set {overlap}")
    record = {**outcome, **provenance}
    record.setdefault("schema", RECORD_SCHEMA)
    record.setdefault("written_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    validate_record(record)
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp{uuid.uuid4().hex[:8]}")
    try:
        with open(temporary, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return record


def read_tuning_record(path, expected_sha256: str | None = None) -> dict:
    """Reads and validates a study record.

    Raises:
        ValueError: the file sha256 differs from `expected_sha256` (when given), the schema differs from
            `RECORD_SCHEMA`, or the record fails `validate_record`.
    """
    if expected_sha256 is not None:
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(f"{path}: sha256 {actual} differs from the expected {expected_sha256}")
    record = json.loads(pathlib.Path(path).read_text())
    if record.get("schema") != RECORD_SCHEMA:
        raise ValueError(f"{path}: schema {record.get('schema')!r}, expected {RECORD_SCHEMA!r}")
    validate_record(record)
    return record


class Ownership:
    """Holds the flock on `<journal>.owner`. The descriptor is shared with a forked child, which keeps the flock
    held after this process died or closed it; `release` unlocks explicitly so a child cannot outlive it."""

    def __init__(self, journal_path: str, descriptor: int, n_stale_locks_removed: int):
        self.journal_path = journal_path
        self.n_stale_locks_removed = n_stale_locks_removed
        self.descriptor = descriptor

    def release(self) -> None:
        """Unlocks and closes the owner descriptor; a second call does nothing."""
        if self.descriptor is not None:
            try:
                fcntl.flock(self.descriptor, fcntl.LOCK_UN)
            finally:
                os.close(self.descriptor)
                self.descriptor = None

    def __enter__(self) -> "Ownership":
        return self

    def __exit__(self, *exception_info) -> None:
        self.release()


def acquire_study_ownership(journal_path, timeout_s: float = 60) -> Ownership:
    """Takes the exclusive flock on `<journal>.owner` and removes a `<journal>.lock` left by a dead writer.

    Polls every `POLL_SECONDS` until the flock is free. Writes the PID and a UTC stamp into the owner file.

    Args:
        journal_path: path of the Optuna journal; its directory is created if missing.
        timeout_s: seconds to wait for another owner to release the flock.

    Returns:
        The held `Ownership`; `n_stale_locks_removed` is 1 if a stale lock was removed, else 0.

    Raises:
        TimeoutError: another process still holds the flock after `timeout_s` seconds.
    """
    journal_path = str(journal_path)
    os.makedirs(os.path.dirname(os.path.abspath(journal_path)), exist_ok=True)
    descriptor = os.open(journal_path + OWNER_SUFFIX, os.O_RDWR | os.O_CREAT, 0o644)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError as error:
            if error.errno not in (errno.EAGAIN, errno.EACCES):
                os.close(descriptor)
                raise
            if time.monotonic() >= deadline:
                os.close(descriptor)
                raise TimeoutError(f"{journal_path}{OWNER_SUFFIX} still owned by another process after {timeout_s} s")
            time.sleep(POLL_SECONDS)

    try:
        n_stale_locks_removed = 0
        lock_path = journal_path + LOCK_SUFFIX
        if os.path.lexists(lock_path):
            os.unlink(lock_path)
            n_stale_locks_removed = 1
        os.ftruncate(descriptor, 0)
        os.write(descriptor, f"pid={os.getpid()} acquired={utc_stamp()}\n".encode())
    except BaseException:
        os.close(descriptor)
        raise
    return Ownership(journal_path, descriptor, n_stale_locks_removed)


# acquire and release are adapted from JournalFileSymlinkLock in optuna/storages/journal/_file.py (optuna 4.2.1),
# used under the MIT licence of optuna:
#
# MIT License
#
# Copyright (c) 2018 Preferred Networks, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
class TimeoutSymlinkLock(JournalFileSymlinkLock):
    """Acquire and release run on this class's own paths, never on the private attributes of the base class"""

    def __init__(self, filepath, timeout_s: float = 60):
        super().__init__(str(filepath))
        self.timeout_s = timeout_s
        self.target_path = str(filepath)
        self.lock_path = self.target_path + LOCK_SUFFIX

    def acquire(self) -> bool:
        """Creates the lock symlink, retrying with exponential backoff (at most 1 s); raises TimeoutError after
        `timeout_s`."""
        deadline = time.monotonic() + self.timeout_s
        sleep_seconds = 0.001
        while True:
            try:
                os.symlink(self.target_path, self.lock_path)
                return True
            except OSError as error:
                if error.errno != errno.EEXIST:
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{self.lock_path} held for more than {self.timeout_s} s")
                time.sleep(sleep_seconds)
                sleep_seconds = min(sleep_seconds * 2, 1)

    def release(self) -> None:
        """Removes the lock symlink by rename and unlink; raises RuntimeError if this process does not hold it."""
        renamed_path = f"{self.lock_path}{uuid.uuid4()}.rename"
        try:
            os.rename(self.lock_path, renamed_path)
            os.unlink(renamed_path)
        except OSError as error:
            raise RuntimeError("Error: did not possess lock") from error
        except BaseException:
            os.unlink(renamed_path)
            raise


def check_lines_decode(journal_path: str, complete_lines: list[bytes]) -> None:
    """Raises `JournalCorrupt` naming the first complete journal line that is not valid JSON."""
    for number, line in enumerate(complete_lines):
        try:
            json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise JournalCorrupt(f"{journal_path} line {number + 1} does not decode: {error}") from error


def repair_journal_tail(journal_path) -> dict | None:
    """Only under `acquire_study_ownership` (or for a file no other process appends to): a foreign append between the
    read and the truncate would be cut off. A missing journal (fresh study) returns None and creates nothing."""
    journal_path = str(journal_path)
    if not os.path.exists(journal_path):
        return None
    with open(journal_path, "rb") as handle:
        content = handle.read()
    if not content:
        return None
    last_newline = content.rfind(b"\n")
    kept = content[:last_newline + 1]
    dropped = content[last_newline + 1:]
    check_lines_decode(journal_path, kept.splitlines())
    if not dropped:
        return None

    quarantined_to = f"{journal_path}.tail.{utc_stamp()}"
    with open(quarantined_to, "wb") as handle:
        handle.write(dropped)
        handle.flush()
        os.fsync(handle.fileno())
    with open(journal_path, "r+b") as handle:
        handle.truncate(len(kept))
        handle.flush()
        os.fsync(handle.fileno())
    return dict(dropped_bytes=len(dropped), quarantined_to=quarantined_to)


def encode_rows(rows: pd.DataFrame) -> str:
    """Serialises a frame (index included) as a base64 Arrow IPC stream for the JSON cache."""
    sink = io.BytesIO()
    table = pa.Table.from_pandas(rows, preserve_index=True)
    with pyarrow.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return base64.b64encode(sink.getvalue()).decode("ascii")


def decode_rows(encoded: str) -> pd.DataFrame:
    """Inverse of `encode_rows`."""
    return pyarrow.ipc.open_stream(base64.b64decode(encoded)).read_all().to_pandas()


class OriginCache:
    """Per-origin cache: result of one origin under one parameter set, keyed by commit; another commit is another
    directory"""

    def __init__(self, root, commit: str, input_sha256: str, git_dirty: bool = False, allow_dirty: bool = False):
        if not commit or any(character not in "0123456789abcdef" for character in commit.lower()):
            raise ValueError(f"OriginCache needs a hexadecimal git commit, got {commit!r}")
        if git_dirty and not allow_dirty:
            raise ValueError("OriginCache refused: the working tree is dirty, so the commit does not identify the "
                             "code; pass allow_dirty=True only for a throwaway cache")
        self.directory = pathlib.Path(root) / commit[:12]
        self.input_sha256 = input_sha256
        self.loaded: dict[str, dict[str, dict]] = {}
        self.tail_repairs: list[dict] = []

    @staticmethod
    def params_key(model_config: dict) -> str:
        """Hex sha256 of the model config as sorted-key JSON."""
        return hashlib.sha256(json.dumps(model_config, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def origin_key(origin) -> str:
        """ISO 8601 text of a tz-aware origin; a tz-naive origin raises ValueError."""
        timestamp = pd.Timestamp(origin)
        if timestamp.tzinfo is None:
            raise ValueError(f"origin {origin!r} is tz-naive; cache keys carry the UTC offset")
        return timestamp.isoformat()

    def file_of(self, params_key: str) -> pathlib.Path:
        """Cache file of one parameter set: `<directory>/<first 16 hex digits>.jsonl`."""
        return self.directory / f"{params_key[:16]}.jsonl"

    def entries_of(self, params_key: str) -> dict[str, dict]:
        """Entries of one parameter set keyed by origin, loaded once; repairs a cut-off file tail first and keeps
        only entries of the current input sha256."""
        if params_key not in self.loaded:
            entries: dict[str, dict] = {}
            path = self.file_of(params_key)
            if path.exists():
                repair = repair_journal_tail(path)
                if repair is not None:
                    self.tail_repairs.append(repair)
                for line in path.read_bytes().splitlines():
                    entry = json.loads(line)
                    if entry["params_key"] == params_key and entry["input_sha256"] == self.input_sha256:
                        entries[entry["origin"]] = entry
            self.loaded[params_key] = entries
        return self.loaded[params_key]

    def get(self, params_key: str, origin) -> dict | None:
        """Cached `rows` and `cost` of one origin under one parameter set, or None if not cached."""
        entry = self.entries_of(params_key).get(self.origin_key(origin))
        if entry is None:
            return None
        return dict(rows=decode_rows(entry["rows"]), cost=entry["cost"])

    def put(self, params_key: str, origin, rows_df: pd.DataFrame, cost: dict) -> None:
        """Appends one origin's rows and cost as a JSON line (fsynced) and adds it to the loaded entries."""
        entries = self.entries_of(params_key)
        entry = dict(params_key=params_key, input_sha256=self.input_sha256, origin=self.origin_key(origin),
                     rows=encode_rows(rows_df), cost=cost)
        line = (json.dumps(entry, allow_nan=False) + "\n").encode()
        self.directory.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.file_of(params_key), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            view = memoryview(line)
            while view:
                view = view[os.write(descriptor, view):]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        entries[entry["origin"]] = entry

    def release(self, params_key: str) -> None:
        """Drops the in-memory entries of one parameter set; the file keeps them and a later read loads them again"""
        self.loaded.pop(params_key, None)
