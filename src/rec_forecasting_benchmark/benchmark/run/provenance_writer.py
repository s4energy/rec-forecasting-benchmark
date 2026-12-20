"""Code state and the JSON provenance sidecar every evaluation output directory carries.

Shared by `evaluate_benchmark.py`, `evaluate_families.py` and the other entry points that write results.
`write_sidecar` starts the sidecar with `git_commit` and `git_dirty` (source tree under `src/`, tracked files only);
`write_evaluation_sidecar`, used by `evaluate_families.py`, takes `full_code_state` (`src/` and `config/`, untracked
files included) and a `status`. Both are followed by the fields the caller names, in the caller's order. Outside a
git checkout the git fields are None.
"""

import hashlib
import json
import pathlib
import subprocess

SOURCE_ROOT = pathlib.Path(__file__).resolve().parents[3]


def code_state() -> dict:
    """`git_commit` (HEAD) and `git_dirty` (tracked changes under `src/`) of the checkout; both None outside git."""
    def git(*arguments: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(SOURCE_ROOT), *arguments], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no", "--", str(SOURCE_ROOT))
    return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=bool(status) if status is not None else None)


def full_code_state(paths: tuple[str, ...] = ("src", "config")) -> dict:
    """Commit and dirty flag over `paths` of the repository, tracked changes and untracked files alike;
    `git_dirty_files` names them (None when git is unavailable)"""
    repository_root = SOURCE_ROOT.parent
    try:
        git = lambda *arguments: subprocess.run(["git", "-C", str(repository_root), *arguments], capture_output=True,
                                                text=True, check=True).stdout
        commit = git("rev-parse", "HEAD").strip()
        status = git("status", "--porcelain", "--untracked-files=all", "--", *paths).splitlines()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return dict(git_commit=None, git_dirty=None, git_dirty_files=None, git_state_paths=list(paths))
    return dict(git_commit=commit, git_dirty=bool(status), git_dirty_files=[line[3:] for line in status],
                git_state_paths=list(paths))


def file_sha256(path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def build_provenance(**fields) -> dict:
    """`code_state()` followed by the caller's fields, in the caller's order."""
    return dict(**code_state(), **fields)


def write_sidecar(path: pathlib.Path, **fields) -> dict:
    """Write `build_provenance(**fields)` as indented JSON with a trailing newline; returns the dict"""
    provenance = build_provenance(**fields)
    pathlib.Path(path).write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def write_evaluation_sidecar(path: pathlib.Path, status: str, **fields) -> dict:
    """Sidecar of a family evaluation: `full_code_state` (src, config, untracked files) and `status`
    (`running` while it computes, `complete` when its tables are written, else the reason it stopped), then `fields`"""
    provenance = dict(**full_code_state(), status=status, **fields)
    pathlib.Path(path).write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    return provenance
