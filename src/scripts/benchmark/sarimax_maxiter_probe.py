"""SARIMAX convergence probe: how many lbfgs iterations does the grid's SARIMAX need, and does the
forecast change once it converges? One origin per process, the inputs built by the grid's own
cell runner (consumption, analysis tier, 26 w, raw), fitted at each maxiter level in turn until a fit converges.
Writes one JSON per (community, origin) with convergence, iterations, log-likelihood, fit seconds and MAE
per lead day, plus the max abs difference of every level's forecast against the first level of
`--maxiter_levels` (default 50).
Reads the local files of the data root only (rec_forecasting_benchmark.benchmark.run.data_loading)."""
import argparse
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.utils.cpu_threads import limit_from_argv

limit_from_argv(sys.argv)

import time

import numpy as np

from rec_forecasting_benchmark.benchmark.run.cell_runner import (build_cell_context, build_origin_inputs,
                                                                 enumerate_origins, fit_arm, predict_arm)
from rec_forecasting_benchmark.benchmark.run.data_loading import (load_analysis_weather, load_community_hourly,
                                                                  load_forecast_tier, set_data_root)
from rec_forecasting_benchmark.benchmark.run.grid import all_window_levels, enumerate_cells, load_grid_spec
from rec_forecasting_benchmark.model_loading import load_modelconfig_from_local_yaml
from rec_forecasting_benchmark.utils.cli_lists import joined_list

GRID = "config/journal_benchmark/grids/grid.yaml"
CONFIG = "config/journal_benchmark/arms/baselines/sarimax_consumption.yaml"


def parse_arguments():
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--community", type=int, required=True, help="community id")
    parser.add_argument("--origin_date", required=True, help="origin day probed (local date)")
    parser.add_argument("--maxiter_levels", nargs="+", default="50,300,3000",
                        help="space or comma separated lbfgs iteration limits")
    parser.add_argument("--n_threads", type=int, default=1, help="CPU threads of the numerical libraries")
    parser.add_argument("--grid", default=GRID, help="grid YAML whose cell runner builds the inputs")
    parser.add_argument("--config", default=CONFIG, help="SARIMAX arm config")
    parser.add_argument("--output_dir", required=True, help="directory of the JSON outputs")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md")
    arguments = parser.parse_args()
    arguments.maxiter_levels = joined_list(arguments.maxiter_levels)
    return arguments
def git_state() -> dict:
    """Commit of the working directory and whether `src/` or `config/` has uncommitted changes."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "config"],
                                capture_output=True, text=True).stdout.strip())
    return dict(git_commit=commit, git_dirty=dirty)


def main():
    """Fits SARIMAX at every maxiter level for one origin and writes its JSON."""
    arguments = parse_arguments()
    if arguments.data_root:
        set_data_root(arguments.data_root)
    spec = load_grid_spec(arguments.grid)
    cell = next(cell for cell in enumerate_cells(spec, "arm=sarimax;tier=analysis;target=consumption",
                                                 [arguments.community], None))
    levels = all_window_levels(spec, None)
    tier = [tier for tier in spec["tiers"] if tier != "analysis"][0]
    forecast_frames = load_forecast_tier(arguments.community, tier, spec.get("forecast_tier_root"),
                                         spec["forecast_tier_file_pattern"])
    context = build_cell_context(
        cell, spec, load_modelconfig_from_local_yaml(arguments.config), load_community_hourly(arguments.community),
        load_analysis_weather(arguments.community, weather_columns=spec["weather_columns"]), forecast_frames,
        arguments.origin_date, arguments.origin_date, n_threads=arguments.n_threads,
        window_level=levels[cell.window], feature_lookback_hours=int(spec["feature_lookback_hours"]))
    origin = enumerate_origins(arguments.origin_date, arguments.origin_date, spec["timezone"])[0]
    inputs, skip_reason = build_origin_inputs(context, origin)
    record = dict(community_id=arguments.community, origin=str(origin), cell_id=cell.cell_id,
                  config=arguments.config,
                  command=" ".join(sys.argv), **git_state(), skip_reason=skip_reason, levels=[])
    out_root = pathlib.Path(arguments.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"community{arguments.community}_{arguments.origin_date}.json"
    if inputs is None:
        out_path.write_text(json.dumps(record, indent=1))
        print(f"skipped: {skip_reason}")
        return

    lead_day = np.arange(context.horizon_hours) // 24 + 1
    baseline = None
    for maxiter in [int(level) for level in arguments.maxiter_levels.split(",")]:
        context.model_config["model_params"]["maxiter"] = maxiter
        started = time.perf_counter()
        model, n_rows = fit_arm(context, inputs)
        fit_seconds = time.perf_counter() - started
        prediction = predict_arm(model, context, inputs)
        baseline = prediction if baseline is None else baseline
        absolute_error = np.abs(prediction - inputs.truth)
        level_record = dict(
            maxiter=maxiter, converged=model.latest_converged, iterations=model.latest_iterations,
            log_likelihood=float(model.fitted_model.llf), fit_seconds=round(fit_seconds, 1), n_fit_rows=n_rows,
            mae_lead_day={str(day): float(absolute_error[lead_day == day].mean()) for day in (1, 2, 3)},
            mae_24_72=float(absolute_error[24:].mean()),  # lead hours 24-71 (lead days 2 and 3)
            max_abs_diff_vs_first_level=float(np.abs(prediction - baseline).max()),
            mean_abs_diff_vs_first_level=float(np.abs(prediction - baseline).mean()),
            truth_mean=float(np.mean(inputs.truth)))
        record["levels"].append(level_record)
        out_path.write_text(json.dumps(record, indent=1))
        print(json.dumps(level_record), flush=True)
        if model.latest_converged:
            break


if __name__ == "__main__":
    main()
