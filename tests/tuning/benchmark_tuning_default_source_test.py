import pathlib
import subprocess

import pytest

from rec_forecasting_benchmark.benchmark.tuning import tuning

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def git_output(*arguments):
    return subprocess.run(["git", "-C", str(REPO_ROOT), *arguments], capture_output=True, text=True,
                          check=True).stdout.strip()


def head_commit_of_checkout() -> str:
    """HEAD of the git checkout whose root is this repository; skips outside one or before the first commit"""
    try:
        top_level = git_output("rev-parse", "--show-toplevel")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("the repository is not a git checkout")
    if pathlib.Path(top_level).resolve() != REPO_ROOT:
        pytest.skip(f"the repository is not the root of its git checkout (top level {top_level})")
    try:
        return git_output("rev-parse", "--verify", "HEAD")
    except subprocess.CalledProcessError:
        pytest.skip("the git checkout has no commit")


def test_a_default_row_written_by_the_head_source_tree_is_accepted():
    tuning.assert_default_row_source("row.parquet", {"git_commit": head_commit_of_checkout(), "git_dirty": False})


def test_a_default_row_from_a_commit_with_another_source_tree_is_refused():
    head_commit_of_checkout()
    last_source_change = git_output("log", "-n", "1", "--format=%H", "HEAD", "--", "src")
    if not last_source_change:
        pytest.skip("no commit changed src/")
    try:
        older_commit = git_output("rev-parse", "--verify", f"{last_source_change}~1")
    except subprocess.CalledProcessError:
        pytest.skip("the last commit that changed src/ has no parent commit")
    try:
        older_tree = git_output("rev-parse", f"{older_commit}:src")
    except subprocess.CalledProcessError:
        pytest.skip("src/ does not exist before the last commit that changed it")
    assert older_tree != git_output("rev-parse", "HEAD:src")
    with pytest.raises(ValueError, match="differs from HEAD"):
        tuning.assert_default_row_source("row.parquet", {"git_commit": older_commit, "git_dirty": False})


@pytest.mark.parametrize("code", [None, {}, {"git_commit": None}, {"git_commit": ""}])
def test_a_default_row_without_a_commit_is_refused(code):
    with pytest.raises(ValueError, match="no git commit"):
        tuning.assert_default_row_source("row.parquet", code)


def test_an_unresolvable_commit_is_refused():
    with pytest.raises(ValueError, match="not resolvable"):
        tuning.assert_default_row_source("row.parquet", {"git_commit": "0" * 40, "git_dirty": False})
