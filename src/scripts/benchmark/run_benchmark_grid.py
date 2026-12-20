"""Runs the benchmark grid: community x target x arm x tier x training window x
normalisation x seed.

    cd <repo> && PYTHONPATH=src python src/scripts/benchmark/run_benchmark_grid.py \
        --grid config/journal_benchmark/grids/grid.yaml \
        --only "community_id=1,2;arm=xgboost,seasonal_naive_168;tier=analysis;seed=1" --dry_run

Every cell writes one Parquet with the predictions of every origin to `<predictions_root>/<grid_hash>/` and, when an
MLflow tracking URI is given, one MLflow run to the experiment the grid spec names; a smoke run therefore never lands
in the directory or the experiment of the paper grid. A cell whose Parquet carries the current spec hash is skipped,
so an interrupted grid resumes. Community data is loaded once per community and run through every variant before the
next community is touched.
"""

import argparse
import logging
import os
import pathlib
import sys
import time

# Before pandas, numpy or torch: OpenBLAS, MKL and OpenMP read their thread count when the shared
# library loads, so a cap applied after the import is a no-op. See rec_forecasting_benchmark/utils/cpu_threads.py.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.utils.cpu_threads import limit_from_argv, limit_torch, report as thread_report

N_THREADS = limit_from_argv(sys.argv)

import pandas as pd

from rec_forecasting_benchmark.benchmark.run.cell_runner import (ArmCannotHonourCell, ArmNotInRegistry,
                                                                 build_cell_context, grid_feature_lookback, run_cell)
from rec_forecasting_benchmark.benchmark.run.data_loading import (analysis_weather_root, load_analysis_weather,
                                                                  load_community_hourly, load_forecast_tier,
                                                                  set_data_root)
from rec_forecasting_benchmark.benchmark.run.grid import (
    alias_records,
    all_window_levels,
    arm_config_path,
    arm_tuned_parameters,
    arm_training_weather,
    cells_table,
    enumerate_cells,
    experiment_name_for,
    forecast_gap_columns,
    forecast_gap_tier,
    grid_hash,
    load_grid_spec,
    spec_hash,
    window_level_for,
)
from rec_forecasting_benchmark.benchmark.run.invariants import (check_leakage_by_substitution, check_seed_determinism,
                                                                common_sample_report)
from rec_forecasting_benchmark.benchmark.run.masks import require_forecast_columns
from rec_forecasting_benchmark.benchmark.run.persistence import (
    CELL_INDEX_FILE,
    cell_is_complete,
    log_cell_to_mlflow,
    predictions_path,
    read_cell,
    write_cell,
    write_cell_index,
    write_run_environment,
)
from rec_forecasting_benchmark.benchmark.run.training_weather import forecast_training_weather
from rec_forecasting_benchmark.benchmark.tuning.tuned_parameters import (fit_window_level, preflight_tuned_cells,
                                                                         tuning_cost_entries)
from rec_forecasting_benchmark.benchmark.tuning.tuning_windows import load_rule
from rec_forecasting_benchmark.model_loading import load_modelconfig_from_local_yaml
from rec_forecasting_benchmark.utils.cli_lists import joined_list

LOGGER = logging.getLogger("run_benchmark_grid")
DEFAULT_TUNING_RULE = "config/journal_benchmark/tuning/tuning_rule.yaml"


class CommunityData:
    """Per community caches, so a community is read once for all its cells"""

    def __init__(self, spec: dict):
        self.spec = spec
        self.hourly, self.weather, self.forecast, self.training = {}, {}, {}, {}

    def hourly_targets(self, community_id: int) -> pd.DataFrame:
        """Hourly target frame of the community (`load_community_hourly`), cached."""
        if community_id not in self.hourly:
            self.hourly[community_id] = load_community_hourly(community_id)
        return self.hourly[community_id]

    def analysis_weather(self, community_id: int) -> pd.DataFrame:
        """Analysis weather of the community with the grid's `weather_columns`, cached."""
        if community_id not in self.weather:
            self.weather[community_id] = load_analysis_weather(community_id, inca_root=analysis_weather_root(self.spec),
                                                         weather_columns=self.spec["weather_columns"])
        return self.weather[community_id]

    def forecast_frames(self, community_id: int) -> dict | None:
        """The forecast tier's frames, needed by every tier for the gap rule; None when not built yet.
        An analysis-only grid reads them from its `forecast_gap_tier`, None when it names none."""
        gap_tier = forecast_gap_tier(self.spec)
        if gap_tier is None:
            return None
        key = (community_id, gap_tier)
        if key not in self.forecast:
            self.forecast[key] = load_forecast_tier(community_id, gap_tier, self.spec.get("forecast_tier_root"),
                                                    self.spec.get("forecast_tier_file_pattern",
                                                                  "{tier}_tier_{lat:.4f}_{lon:.4f}.parquet"))
        return self.forecast[key]

    def training_weather(self, community_id: int, lead_day: int) -> pd.DataFrame | None:
        """The MOS series W_k of a community (training_weather.py), cached; None without a forecast tier"""
        key = (community_id, lead_day)
        if key not in self.training:
            frames = self.forecast_frames(community_id)
            require_forecast_columns(frames, list(self.spec["weather_columns"]),
                                     f"community {community_id}: the training weather of lead day {lead_day}")
            self.training[key] = (None if frames is None else forecast_training_weather(
                frames, lead_day, self.spec["timezone"], list(self.spec["weather_columns"])))
        return self.training[key]

    def drop(self, community_id: int) -> None:
        """Releases every cached frame of the community."""
        self.hourly.pop(community_id, None)
        self.weather.pop(community_id, None)
        for key in [key for key in self.training if key[0] == community_id]:
            self.training.pop(key)
        for key in [key for key in self.forecast if key[0] == community_id]:
            self.forecast.pop(key)


def parse_arguments():
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", default="config/journal_benchmark/grids/grid.yaml", help="grid YAML")
    parser.add_argument("--only", default=None,
                        help="key=v1,v2;key=v3 over community_id, target, arm, tier, window, normalisation, seed")
    parser.add_argument("--dry_run", action="store_true", help="print the cell list and count, run nothing")
    parser.add_argument("--start", default=None, help="first origin day (local date, inclusive), overrides the spec's "
                                                      "evaluation window")
    parser.add_argument("--end", default=None, help="last origin day (local date, inclusive), overrides the spec's "
                                                    "evaluation window")
    parser.add_argument("--communities", nargs="+", default=None,
                        help="space or comma separated community ids, bypasses the admitted list for every target")
    parser.add_argument("--windows", nargs="+", default=None,
                        help="space or comma separated training windows for every arm, e.g. 26w; overrides the spec")
    parser.add_argument("--predictions_dir", default=None,
                        help="predictions root; the cells go to <predictions_dir>/<grid_hash>/; default the grid's "
                             "predictions_root")
    parser.add_argument("--experiment", default=None,
                        help="MLflow experiment; overrides mlflow.experiment_name, use it for smoke runs")
    parser.add_argument("--mlflow_uri", default=os.getenv("JOURNAL_MLFLOW_TRACKING_URI"),
                        help="MLflow tracking URI; without it (or the environment variable) only the Parquet tables "
                             "are written")
    parser.add_argument("--no_mlflow", action="store_true", help="write the Parquet tables only, no MLflow run")
    parser.add_argument("--data_root", default=None,
                        help="directory with communities/, sites.csv, inca/, aifs_tier/ (docs/data_schema.md); "
                             "overrides the grid's data_root and the BENCHMARK_DATA_ROOT environment variable")
    parser.add_argument("--n_threads", type=int, default=1, help="CPU threads of the numerical libraries")
    parser.add_argument("--device", default=None, help="overrides the arm's device parameter where it has one")
    parser.add_argument("--tuning_rule", default=DEFAULT_TUNING_RULE,
                        help="tuning rule file; read only when the grid has a tuned arm, for the check "
                             "that a record's tuning end is the rule's and precedes the arm's first origin")
    parser.add_argument("--force", action="store_true", help="rerun cells whose Parquet already matches")
    parser.add_argument("--check_invariants", action="store_true",
                        help="check seed determinism and leakage by substitution on every run cell and report "
                             "the common sample over all written cells")
    arguments = parser.parse_args()
    arguments.communities = joined_list(arguments.communities)
    arguments.windows = joined_list(arguments.windows)
    return arguments
def load_arm_configs(spec: dict) -> dict[pathlib.Path, dict]:
    """Every arm config of the grid that exists on disk, so the grid wide feature lookback is known
    before the first cell runs"""
    configs = {}
    for arm in spec["arms"]:
        for target in spec["targets"]:
            path = arm_config_path(spec, arm, target)
            if path.exists() and path not in configs:
                configs[path] = load_modelconfig_from_local_yaml(str(path))
    return configs


def resolve_feature_lookback(spec: dict, configs: dict) -> int:
    """The spec's grid wide lookback, checked against what the arm configs actually need"""
    needed = grid_feature_lookback(configs.values())
    declared = spec.get("feature_lookback_hours")
    if declared is None:
        LOGGER.warning("grid spec has no 'feature_lookback_hours', using the computed %d h", needed)
        return needed
    if int(declared) < needed:
        raise ValueError(f"feature_lookback_hours is {declared} h but an arm config needs {needed} h; "
                         "raise it in the grid spec, otherwise origin admission is not arm independent")
    if int(declared) > needed:
        LOGGER.info("feature_lookback_hours %s h exceeds the %d h the arm configs need", declared, needed)
    return int(declared)


def main() -> int:
    """Runs (or with `--dry_run` lists) the grid cells and writes the outputs; returns 1 when no cell matches."""
    arguments = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)

    spec = load_grid_spec(arguments.grid)
    if arguments.data_root or spec.get("data_root"):
        set_data_root(arguments.data_root or spec["data_root"])
    communities = [int(community) for community in arguments.communities.split(",")] if arguments.communities else None
    windows = [window.strip() for window in arguments.windows.split(",")] if arguments.windows else None
    cells = enumerate_cells(spec, arguments.only, communities, windows)
    start = arguments.start or spec["evaluation_window"]["start"]
    end = arguments.end or spec["evaluation_window"]["end"]
    predictions_root = pathlib.Path(arguments.predictions_dir or spec["predictions_root"])
    experiment_name = experiment_name_for(spec, arguments.experiment)
    levels_by_label = all_window_levels(spec, windows)
    directory_hash = grid_hash(spec, start, end, arguments.device)

    gap_tier, gap_columns = forecast_gap_tier(spec), forecast_gap_columns(spec)

    print(f"\n{len(cells)} cells, origins {start} to {end}, predictions directory {predictions_root / directory_hash}, "
          f"mlflow experiment {experiment_name}\nanalysis weather {analysis_weather_root(spec)} "
          f"{list(spec['weather_columns'])}, forecast gap rule from tier {gap_tier} on {gap_columns}\n")
    if not cells:
        LOGGER.error("no cell matches the grid and the --only filter")
        return 1
    if arguments.dry_run:
        print(cells_table(cells).to_string(index=False))
        aliases = alias_records(spec, cells)
        if aliases:
            print(f"\n{len(aliases)} alias cells (weather free arms in a forecast tier):")
            print(pd.DataFrame(aliases).to_string(index=False))
        return 0

    limit_torch(arguments.n_threads)
    if arguments.n_threads != N_THREADS:
        LOGGER.warning("the environment was capped at %d threads before the imports but --n_threads "
                       "is %d; the BLAS libraries keep %d", N_THREADS, arguments.n_threads, N_THREADS)
    LOGGER.info("thread limits: %s", thread_report())
    arm_configs = load_arm_configs(spec)
    feature_lookback = resolve_feature_lookback(spec, arm_configs)
    LOGGER.info("grid wide feature lookback: %d h", feature_lookback)

    def config_path_of(cell):
        return arm_config_path(spec, cell.arm, cell.target)

    tuning_rule = (load_rule(arguments.tuning_rule)
                   if any(arm_tuned_parameters(spec, cell.arm) for cell in cells) else None)
    prepared_cells, record_missing = preflight_tuned_cells(
        spec, cells, lambda cell: arm_configs.get(config_path_of(cell)), tuning_rule)
    tuned_cell_count = sum(1 for cell in cells if arm_tuned_parameters(spec, cell.arm))
    if record_missing:
        LOGGER.warning("%d of %d tuned cells have no transfer record yet and are skipped", len(record_missing),
                       tuned_cell_count)
    # before the first cell: a grid that crashes on day 60 must still say what produced the cells
    # it did finish, also when the grid is split into several `--only` runs
    write_run_environment(predictions_root, directory_hash, extra={"cells": len(cells)})

    data = CommunityData(spec)
    summaries, invariant_reports, index_records = [], [], []

    def flush_index():
        """Written after every cell, merged with what the directory holds, so a crash or a
        run restricted with `--only` never leaves scoring with a partial ledger.

        A failure here must never end the grid: the cell's Parquet is already on disk and is the
        durable record, the index is a convenience that the next flush rebuilds.
        """
        try:
            return write_cell_index(predictions_root, directory_hash, index_records)
        except Exception as error:  # noqa: BLE001
            LOGGER.error("cell index not written (%s: %s); the parquet files are unaffected and "
                         "the next cell rewrites the index", type(error).__name__, error)
            return None

    for index, cell in enumerate(cells):
        config_path = arm_config_path(spec, cell.arm, cell.target)
        level = levels_by_label.get(cell.window) or window_level_for(spec, cell.window, windows)
        if not config_path.exists():
            LOGGER.warning("%s: arm config %s missing, cell skipped", cell.cell_id, config_path)
            summaries.append(dict(cell_id=cell.cell_id, status="arm_config_missing"))
            continue
        if cell.cell_id in record_missing:
            LOGGER.warning("%s: transfer record not found, cell skipped", cell.cell_id)
            summaries.append(dict(cell_id=cell.cell_id, status="tuning_record_missing"))
            continue
        model_config, tuned = prepared_cells[cell.cell_id]
        level = fit_window_level(spec, cell, tuned, level)
        cell_hash = spec_hash(spec, cell, config_path.read_text(), start, end, level, arguments.device, tuned=tuned)
        index_records.append(dict(cell.as_dict(), cell_id=cell.cell_id, status="run", alias_of=None,
                                  spec_hash=cell_hash,
                                  path=f"{directory_hash}/{cell.cell_id}.parquet"))
        if cell_is_complete(predictions_root, cell.cell_id, cell_hash, directory_hash) and not arguments.force:
            LOGGER.info("%s: Parquet with spec hash %s exists, skipped", cell.cell_id, cell_hash)
            summaries.append(dict(cell_id=cell.cell_id, status="already_done"))
            continue

        started = time.perf_counter()
        try:
            context = build_cell_context(
                cell, spec, model_config, data.hourly_targets(cell.community_id),
                data.analysis_weather(cell.community_id), data.forecast_frames(cell.community_id), start, end,
                n_threads=arguments.n_threads, device=arguments.device, window_level=level,
                feature_lookback_hours=feature_lookback,
                training_weather=data.training_weather(cell.community_id, declared["lead_day"])
                if (declared := arm_training_weather(spec, cell.arm)) else None)
        except ArmNotInRegistry as error:
            LOGGER.warning("%s: %s, cell skipped", cell.cell_id, error)
            summaries.append(dict(cell_id=cell.cell_id, status="arm_not_in_registry"))
            continue
        except FileNotFoundError as error:
            LOGGER.warning("%s: %s, cell skipped", cell.cell_id, error)
            summaries.append(dict(cell_id=cell.cell_id, status="tier_not_available"))
            continue
        except ArmCannotHonourCell as error:
            LOGGER.error("%s: %s, this cell fails, the grid continues", cell.cell_id, error)
            summaries.append(dict(cell_id=cell.cell_id, status="cell_failed", error=f"{type(error).__name__}: {error}"))
            index_records[-1].update(status="cell_failed", path=None, spec_hash=None)
            flush_index()
            continue

        try:
            result = run_cell(context)
        except Exception as error:  # noqa: BLE001 - one cell never takes the grid down
            LOGGER.exception("%s: cell raised %s, the grid continues", cell.cell_id, type(error).__name__)
            summaries.append(dict(cell_id=cell.cell_id, status="cell_failed", error=f"{type(error).__name__}: {error}"))
            index_records[-1].update(status="cell_failed", path=None, spec_hash=None)
            flush_index()
            continue
        extra_tags = dict(evaluation_start=start, evaluation_end=end)
        if tuned is not None:
            result.cost.update(tuning_cost_entries(tuned))
            extra_tags.update(tuning_source=tuned["tuning_source"], tuning_record_sha256=tuned["tuning_record_sha256"])
        parquet_path = write_cell(predictions_root, cell, result.predictions, result.cost, result.skipped_counts(),
                                  cell_hash, result.skipped, directory_hash=directory_hash,
                                  require_tuning_provenance=tuned is not None)
        run_id = None
        if arguments.mlflow_uri and not arguments.no_mlflow:
            run_id = log_cell_to_mlflow(arguments.mlflow_uri, experiment_name, cell, result.cost,
                                        result.skipped_counts(), parquet_path, cell_hash, extra_tags=extra_tags)
        flush_index()
        seconds = time.perf_counter() - started
        summaries.append(dict(cell_id=cell.cell_id, status="run", origins=result.n_origins,
                              scored=result.cost["n_origins_scored"], failed=result.cost["n_failed_origins"],
                              fit_rows=result.cost["n_fit_rows"], seconds=round(seconds, 1),
                              fit_seconds=result.cost["fit_seconds"], predict_seconds=result.cost["predict_seconds"],
                              mlflow_run=run_id, **{f"skipped_{k}": v for k, v in result.skipped_counts().items()}))

        if arguments.check_invariants:
            report = dict(cell_id=cell.cell_id, seed=check_seed_determinism(context),
                          leakage=check_leakage_by_substitution(context))
            invariant_reports.append(report)
            LOGGER.info("%s: invariants %s", cell.cell_id, report)

        next_community = cells[index + 1].community_id if index + 1 < len(cells) else None
        if next_community != cell.community_id:
            data.drop(cell.community_id)

    index_records += [dict(record, spec_hash=None,
                           path=next((run["path"] for run in index_records if run["cell_id"] == record["alias_of"]),
                                     None))
                      for record in alias_records(spec, cells)]
    index_path = flush_index()

    summary = pd.DataFrame(summaries)
    print("\n" + summary.to_string(index=False) + "\n")
    print(f"cell index ({CELL_INDEX_FILE}, {len(index_records)} rows): {index_path}\n")

    if arguments.check_invariants:
        written = []
        for record in index_records:
            if record["status"] != "run" or not record["spec_hash"]:
                continue
            path = predictions_path(predictions_root, record["cell_id"], directory_hash)
            if path.exists():
                written.append(read_cell(path)[0])
        report = common_sample_report(written, spec["control_arm"], tiers=list(spec["tiers"]))
        print("common sample:")
        print((report.to_string(index=False) if len(report) else "no scored cell") + "\n")
        for entry in invariant_reports:
            print(entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
