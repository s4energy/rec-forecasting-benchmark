"""Audits stored cells against the spec hash the current grid and configs would give them.

    cd <repo> && PYTHONPATH=src python src/scripts/benchmark/audit_grid_cells.py \
        --grid config/journal_benchmark/grids/grid.yaml --only "arm=xgboost;seed=1"

For every cell the grid enumerates, the spec hash is computed exactly as `run_benchmark_grid.py`
computes it (arm entry, arm config text, window level, normalisation, start, end, device, the resolved tuned
parameters of a tuned arm) and compared
with the hash stored in the cell's Parquet. A cell is `done` (same hash), `stale` (a table exists with
another or no hash: the driver would move it to quarantine and recompute) or `missing`. Only the Parquet
footer and the `origin`, `failed` and `device` columns are read. Exit code 1 if any cell is stale, and
with `--fail_on_missing` if any is missing or has no tuning record. A tuned cell is hashed with the
level it is fitted on (`tuned_parameters.fit_window_level`) and a stored tuned cell whose `window_length` is not the
tuned window is listed as a window mismatch by cell_id (exit code 1). Reads only the stored cells and writes nothing.
"""

import argparse
import json
import pathlib
import sys

import pandas as pd
import pyarrow.parquet as pq

from rec_forecasting_benchmark.benchmark.run.grid import (
    all_window_levels,
    arm_config_path,
    window_hours,
    arm_tuned_parameters,
    enumerate_cells,
    grid_hash,
    load_grid_spec,
    spec_hash,
)
from rec_forecasting_benchmark.benchmark.run.persistence import (METADATA_COST, predictions_path,
                                                                 stored_hash)
from rec_forecasting_benchmark.benchmark.tuning.tuned_parameters import fit_window_level, preflight_tuned_cells
from rec_forecasting_benchmark.benchmark.tuning.tuning_windows import load_rule
from rec_forecasting_benchmark.utils.cli_lists import joined_list

STATUS_DONE, STATUS_STALE, STATUS_MISSING, STATUS_NO_CONFIG = "done", "stale", "missing", "arm_config_missing"
STATUS_NO_TUNING_RECORD = "no_tuning_record"
DEFAULT_TUNING_RULE = "config/journal_benchmark/tuning/tuning_rule.yaml"
AUDIT_COLUMNS = ("origin", "failed", "device")
GROUP_COLUMNS = ["arm", "window", "normalisation", "tier"]


def table_facts(path: pathlib.Path) -> dict:
    """Origins, failed origins and devices of one table; columns the table lacks stay missing"""
    present = [name for name in AUDIT_COLUMNS if name in pq.read_schema(path).names]
    table = pq.read_table(path, columns=present).to_pandas()
    facts = dict(n_origins=int(table["origin"].nunique()) if "origin" in table else None,
                 n_failed_origins=None, devices="n/a")
    if "failed" in table and "origin" in table:
        facts["n_failed_origins"] = int(table.loc[table["failed"].fillna(False).astype(bool), "origin"].nunique())
    if "device" in table:
        facts["devices"] = ",".join(sorted(table["device"].dropna().astype(str).unique()))
    return facts


def window_mismatch(path: pathlib.Path, tuned: dict | None) -> bool:
    """A tuned cell whose stored fit window (cost.window_length, hours) is not the tuned window"""
    tuned_window = (tuned or {}).get("tuned_parameters", {}).get("window")
    if tuned_window is None:
        return False
    cost = json.loads((pq.read_schema(path).metadata or {}).get(METADATA_COST, b"{}"))
    stored = cost.get("window_length")
    return stored is None or window_hours(stored) != window_hours(tuned_window)


def arm_config_of(spec: dict, cell):
    """The parsed arm config of a cell as the driver reads it, None when the file is absent"""
    from rec_forecasting_benchmark.model_loading import load_modelconfig_from_local_yaml

    path = arm_config_path(spec, cell.arm, cell.target)
    return load_modelconfig_from_local_yaml(str(path)) if path.exists() else None


def tuned_preflight(spec: dict, cells: list, tuning_rule_path: str) -> tuple[dict[str, dict], set[str]]:
    """The tuned-parameter resolution of the tuned cells exactly as the driver makes it (it enters the spec hash),
    and the ids of the cells whose transfer record is absent; a record the rule refuses raises"""
    if not any(arm_tuned_parameters(spec, cell.arm) for cell in cells):
        return {}, set()
    prepared, record_missing = preflight_tuned_cells(spec, cells, lambda cell: arm_config_of(spec, cell),
                                                     load_rule(tuning_rule_path))
    return {cell_id: tuned for cell_id, (_, tuned) in prepared.items()}, record_missing


def audit_cells(spec: dict, cells: list, start, end, device: str | None, predictions_root: pathlib.Path,
                windows_override: list[str] | None = None, tuning_rule_path: str = DEFAULT_TUNING_RULE) -> pd.DataFrame:
    """One row per cell: its fields, `cell_id`, the status (done, stale, missing, no config, no tuning record) and, for
    a stored table, the origin and failed counts, the devices and the tuned-window mismatch flag.

    Args:
        start: first origin day (local date, inclusive), as passed to the run.
        end: last origin day (local date, inclusive), as passed to the run.
        device: device override of the run (None = the configs' devices); enters the grid and spec hash.
    """
    levels = all_window_levels(spec, windows_override)
    directory_hash = grid_hash(spec, start, end, device)
    tuned_by_cell, tuning_record_missing = tuned_preflight(spec, cells, tuning_rule_path)
    rows = []
    for cell in cells:
        record = dict(cell.as_dict(), cell_id=cell.cell_id, n_origins=None, n_failed_origins=None, devices="")
        config_path = arm_config_path(spec, cell.arm, cell.target)
        if not config_path.exists():
            rows.append(dict(record, status=STATUS_NO_CONFIG))
            continue
        if cell.cell_id in tuning_record_missing:
            rows.append(dict(record, status=STATUS_NO_TUNING_RECORD))
            continue
        tuned = tuned_by_cell.get(cell.cell_id)
        fit_level = fit_window_level(spec, cell, tuned, levels[cell.window])
        current = spec_hash(spec, cell, config_path.read_text(), start, end, fit_level, device,
                            tuned=tuned)
        path = predictions_path(predictions_root, cell.cell_id, directory_hash)
        if not path.exists():
            rows.append(dict(record, status=STATUS_MISSING))
            continue
        status = STATUS_DONE if stored_hash(path) == current else STATUS_STALE
        rows.append(dict(record, status=status, window_mismatch=window_mismatch(path, tuned), **table_facts(path)))
    return pd.DataFrame(rows)


def parse_arguments():
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", default="config/journal_benchmark/grids/grid.yaml",
                        help="grid YAML whose cells are audited")
    parser.add_argument("--only", default=None,
                        help="key=v1,v2;key=v3 over community_id, target, arm, tier, window, normalisation, seed")
    parser.add_argument("--start", default=None,
                        help="first origin day (local date, inclusive) as passed to the run; default the grid's "
                             "evaluation window")
    parser.add_argument("--end", default=None,
                        help="last origin day (local date, inclusive) as passed to the run; default the grid's "
                             "evaluation window")
    parser.add_argument("--device", default=None, help="as passed to the run")
    parser.add_argument("--communities", nargs="+", default=None,
                        help="space or comma separated community ids as passed to the run")
    parser.add_argument("--windows", nargs="+", default=None,
                        help="space or comma separated training windows as passed to the run")
    parser.add_argument("--predictions_dir", default=None,
                        help="predictions root of the run; default the grid's predictions_root")
    parser.add_argument("--tuning_rule", default=DEFAULT_TUNING_RULE,
                        help="tuning rule file; read only when the grid has a tuned arm, for the check "
                             "that a record's tuning end is the rule's and precedes the arm's first origin")
    parser.add_argument("--fail_on_missing", action="store_true",
                        help="exit code 1 also when a cell is missing or has no tuning record")
    arguments = parser.parse_args()
    arguments.communities = joined_list(arguments.communities)
    arguments.windows = joined_list(arguments.windows)
    return arguments
def main() -> int:
    """Audits the cells, prints the status tables and returns the exit code (1 on stale or mismatched cells)."""
    arguments = parse_arguments()
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)
    spec = load_grid_spec(arguments.grid)
    communities = [int(community) for community in arguments.communities.split(",")] if arguments.communities else None
    windows = [window.strip() for window in arguments.windows.split(",")] if arguments.windows else None
    cells = enumerate_cells(spec, arguments.only, communities, windows)
    start = arguments.start or spec["evaluation_window"]["start"]
    end = arguments.end or spec["evaluation_window"]["end"]
    predictions_root = pathlib.Path(arguments.predictions_dir or spec["predictions_root"])
    audit = audit_cells(spec, cells, start, end, arguments.device, predictions_root, windows, arguments.tuning_rule)
    print(f"{len(cells)} cells, origins {start} to {end}, directory "
          f"{predictions_root / grid_hash(spec, start, end, arguments.device)}")
    if audit.empty:
        print("no cell matches the grid and the --only filter")
        return 1

    counts = audit.groupby(GROUP_COLUMNS + ["status"]).size().unstack("status", fill_value=0)
    print("\ncells per arm, window, normalisation, tier:")
    print(counts.to_string())
    print("\nstatus totals: " + ", ".join(f"{status} {count}" for status, count
                                          in audit["status"].value_counts().sort_index().items()))
    done = audit[audit["status"] == STATUS_DONE]
    print(f"origins in done cells: {int(done['n_origins'].fillna(0).sum())}, failed origins: "
          f"{int(done['n_failed_origins'].fillna(0).sum())}, cells with a failed origin: "
          f"{int((done['n_failed_origins'].fillna(0) > 0).sum())}")
    print("devices (cells): " + ", ".join(f"{device or '(none)'} {count}" for device, count
                                          in done["devices"].value_counts().sort_index().items()))
    for status in (STATUS_STALE, STATUS_MISSING, STATUS_NO_CONFIG,
                   STATUS_NO_TUNING_RECORD):
        listed = audit.loc[audit["status"] == status, "cell_id"]
        if len(listed):
            print(f"\n{status} ({len(listed)}):\n" + "\n".join(listed.head(50)) + ("\n..." if len(listed) > 50 else ""))
    flagged = audit["window_mismatch"].fillna(False).astype(bool) if "window_mismatch" in audit else False
    mismatched = audit.loc[flagged] if "window_mismatch" in audit else audit.iloc[0:0]
    if len(mismatched):
        print(f"\nwindow mismatch, stored fit window is not the tuned window ({len(mismatched)}):\n"
              + "\n".join(mismatched["cell_id"].head(50)) + ("\n..." if len(mismatched) > 50 else ""))
    stale = int((audit["status"] == STATUS_STALE).sum())
    missing = int((audit["status"] != STATUS_DONE).sum()) - stale
    return 1 if stale or len(mismatched) or (arguments.fail_on_missing and missing) else 0


if __name__ == "__main__":
    sys.exit(main())
