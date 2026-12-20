"""Cap the CPU parallelism of the numerical libraries, early enough that it takes effect.

OpenBLAS, MKL and OpenMP read their thread count **once, when the shared library is loaded**.
Setting `OMP_NUM_THREADS` after `import numpy` or `import torch` therefore does nothing.

`limit_from_argv` must run before any of those imports - the first statement of the entrypoint,
above the `import pandas` line - so it reads the thread count out of `sys.argv` itself rather than
waiting for argparse. `limit_torch` is the part that can only be done after `import torch`; the
entry points call it once the arguments are parsed.

Without the cap the gradient-boosted trees run on the thread count named in their own parameters, while
SARIMAX, ridge and every scipy path run on all cores. The cap gives every arm the same thread count, so
runs are comparable across arms and reproducible.
"""

import logging
import os

LOGGER = logging.getLogger("utils.cpu_threads")

THREAD_ENVIRONMENT_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
DEFAULT_FLAG = "--n_threads"


def limit_environment(n_threads: int):
    """Set every thread-count variable the numerical stack reads at load time"""
    n_threads = max(1, int(n_threads))
    for variable in THREAD_ENVIRONMENT_VARIABLES:
        os.environ[variable] = str(n_threads)
    return n_threads


def limit_from_argv(argv, flag: str = DEFAULT_FLAG, default: int = 1) -> int:
    """Read the thread count out of the raw argv and apply it. Call before importing numpy."""
    n_threads = default
    for position, token in enumerate(argv):
        if token == flag and position + 1 < len(argv):
            n_threads = argv[position + 1]
            break
        if token.startswith(f"{flag}="):
            n_threads = token.split("=", 1)[1]
            break
    try:
        return limit_environment(int(n_threads))
    except (TypeError, ValueError):
        return limit_environment(default)


def limit_torch(n_threads: int):
    """The half that can only happen after `import torch`"""
    import torch

    n_threads = max(1, int(n_threads))
    torch.set_num_threads(n_threads)
    try:
        torch.set_num_interop_threads(n_threads)
    except RuntimeError:
        # only settable before the first parallel region; already fixed for this process
        pass


def report() -> dict:
    """What the libraries actually ended up with, for the cell's cost record"""
    state = {variable: os.environ.get(variable) for variable in THREAD_ENVIRONMENT_VARIABLES}
    try:
        import threadpoolctl

        state["threadpools"] = {pool["internal_api"]: pool["num_threads"]
                                for pool in threadpoolctl.threadpool_info()}
    except Exception:  # noqa: BLE001 - threadpoolctl is a diagnostic, never a requirement
        state["threadpools"] = None
    return state
