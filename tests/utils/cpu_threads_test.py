"""The CPU thread cap, which only works if it runs before the numerical libraries load."""
import json
import pathlib
import subprocess
import sys

import pytest

from rec_forecasting_benchmark.utils.cpu_threads import THREAD_ENVIRONMENT_VARIABLES, limit_environment, limit_from_argv

SOURCE_ROOT = str(pathlib.Path(__file__).resolve().parents[2] / "src")

PROBE = """
import json, sys, time
sys.path.insert(0, {source_root!r})
{cap}
import numpy as np
from rec_forecasting_benchmark.utils.cpu_threads import report
a = np.random.default_rng(0).random((1600, 1600))
start_wall, start_cpu = time.perf_counter(), time.process_time()
for _ in range(3):
    a @ a
wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
print(json.dumps({{"pools": report().get("threadpools"), "ratio": cpu / wall}}))
"""


def run_probe(cap: str) -> tuple[dict, float]:
    """Returns the thread pools as a dict and the cpu/wall ratio.

    The pools come back as JSON so the test compares numbers; a substring test on the printed dict
    (`"1" in "{'openblas': 16}"`) would pass at sixteen threads, exactly when the cap has failed.
    """
    result = subprocess.run([sys.executable, "-B", "-c", PROBE.format(cap=cap, source_root=SOURCE_ROOT)],
                            capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"})
    assert result.returncode == 0, result.stderr[-800:]
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    return payload["pools"] or {}, float(payload["ratio"])


def test_capping_before_the_numpy_import_actually_limits_blas():
    """Setting the thread variables before `import numpy` caps every BLAS pool at one thread and keeps
    the matrix multiply serial, so a runtime comparison measures the method, not the thread count."""
    pools, ratio = run_probe('from rec_forecasting_benchmark.utils.cpu_threads import limit_from_argv\n'
                             'limit_from_argv(["--n_threads", "1"])')
    assert pools, "threadpoolctl reported nothing, so this test proves nothing"
    assert all(count == 1 for count in pools.values()), f"a thread pool is still wide: {pools}"
    assert ratio < 2.0, f"cpu/wall {ratio} means the BLAS call is still parallel"


def test_capping_after_the_numpy_import_does_not_work_and_that_is_why_the_order_matters():
    """Capping after `import numpy` has no effect; this is why the cap runs before the numerical imports."""
    _, capped_late = run_probe('import numpy  # noqa: F401 - loaded before the cap, on purpose\n'
                               'from rec_forecasting_benchmark.utils.cpu_threads import limit_from_argv\n'
                               'limit_from_argv(["--n_threads", "1"])')
    _, capped_early = run_probe('from rec_forecasting_benchmark.utils.cpu_threads import limit_from_argv\n'
                                'limit_from_argv(["--n_threads", "1"])')
    assert capped_early < capped_late, (
        f"capping early ({capped_early}) must beat capping late ({capped_late}); if this fails on a "
        "single-core machine the test is meaningless, not the code")


@pytest.mark.parametrize("argv, expected", [
    (["prog", "--n_threads", "4"], 4),
    (["prog", "--n_threads=7"], 7),
    (["prog"], 1),
    (["prog", "--n_threads", "nonsense"], 1),
    (["prog", "--n_threads", "0"], 1),
    (["prog", "--n_threads"], 1),
])
def test_the_thread_count_is_read_out_of_the_raw_argv(argv, expected):
    """argparse has not run yet at that point in the entrypoint, so argv is parsed by hand."""
    assert limit_from_argv(argv) == expected


def test_every_variable_the_stack_reads_is_set():
    limit_environment(3)
    import os
    for variable in THREAD_ENVIRONMENT_VARIABLES:
        assert os.environ[variable] == "3", f"{variable} was not set"
