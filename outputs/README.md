# Outputs

Default place of the predictions, scores, tuning outputs and figures of the entry points (`--output_dir` of the
figure and evaluation entry points, for example `outputs/figures`). It ships empty: only this file and the
`.gitkeep` placeholders are tracked, everything else in it is ignored by git.

The Quickstart (README) writes, all under `outputs/`:

| path | content |
|---|---|
| `admitted_communities.csv`, `admission_log.md` | admission criteria per community, and the log |
| `generation_strata.csv` | generation stratum per community |
| `predictions/<grid_hash>/<cell_id>.parquet` | prediction and truth per origin and lead hour, `failed`, `device` |
| `predictions/<grid_hash>/<cell_id>.json` | cost record and skipped origins of a cell |
| `predictions/<grid_hash>/cell_index.csv` | all cells of the run, alias cells included |
| `predictions/<grid_hash>/run_environment.json` | host, interpreter, library versions and commit of the run |
| `scores/summary.md` | MASE per model, forecast-weather cost, models against the control, error by lead day |
| `scores/*.csv`, `scores/*.parquet` | the tables of the summary as files, among them `roster.csv` and `lead_day_profile.csv`; on synthetic data, not the paper's numbers |

Grid runs of your own write to `predictions/<grid_hash>/` in the same layout (`predictions_root` of the grid file);
the columns of the prediction tables are in [`docs/data_schema.md`](../docs/data_schema.md), section Prediction
tables. The paper's tables come from `evaluate_benchmark.py`, which the paper's commands point at
`scores/<target>/common_origins/` ([`docs/reproduce_paper.md`](../docs/reproduce_paper.md)). Tuning runs write their
records to `tuning/<label>/` ([`docs/tuned_hyperparameters.md`](../docs/tuned_hyperparameters.md)).
