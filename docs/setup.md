# Setup

Environments, devices, data root and tests of the paper's short-term forecasting benchmark.

| | Quickstart (README) | paper runs (`docs/reproduce_paper.md`) |
|---|---|---|
| environments | main environment | main environment, plus the Timestral environment for the Timestral grids |
| device | one CPU core | a GPU for the arms that request `cuda` (they fall back to `cpu`, see CPU and GPU) |
| data | synthetic, generated | your community data plus the weather downloads (`docs/data_schema.md`) |
| git checkout | needed to write cells | needed to write cells; tuning runs also need a clean, tagged checkout |

## Python

Python 3.12 (`requires-python = "==3.12.*"` in `pyproject.toml`) on Linux x86_64, the platform of the paper's runs:
loading TiRex-2 imports Triton (`rec_forecasting_benchmark/models/tirex_model.py`), which is published for Linux only. All
dependencies are pinned to exact versions there, including `torch==2.8.0`.

The paper's runs used torch 2.7.0+cu128; why the install pins 2.8.0 is in
[`computational_environment.md`](computational_environment.md), section Compatibility note. A rerun with torch 2.8.0
may differ from the paper's predictions in the last digits of the torch-based models.

## Main environment

Install from the repository root with the commands of the README (section Installation).
`pyproject.toml` declares three extras:

| extra | pins | needed for |
|---|---|---|
| `test` | `pytest==8.4.0` | the test suite |
| `mlflow` | `mlflow==2.21.3` | optional result logging of the grid runner (below) |
| `timestral` | `timestral==1.0.0` | Timestral arms, in their own environment (below) |

Combine extras as `pip install -e ".[test,mlflow]"`. The installed package is `rec_forecasting_benchmark` (from `src/`). The README
runs the entry points from the repository root with `PYTHONPATH=src`; some entry points also put `src/` on the
path themselves.

## Command-line conventions

- List flags (`--arms`, `--tiers`, `--communities`, `--targets`, ...) take space-separated or comma-separated items,
  or both mixed: `--tiers analysis aifs` and `--tiers analysis,aifs` are the same.
- Dates name one of three kinds of day, stated in each `--help`: the origin day D-1 (00:00 Europe/Vienna, the grid
  window and `--common_start`), the issue day D (03:00 Europe/Vienna, the admission window and the forecast tier) and
  the run day of an NWP run (UTC). The origin day is the issue day minus one, so the grid window starts on 2025-02-28
  while the admission window and the tier start on 2025-03-01. Each date help also says whether the bound is
  inclusive or exclusive.

## Timestral environment

The `timestral` extra is not installed into the main environment. The Timestral arms run in a second environment
with the same pinned dependencies (including `torch==2.8.0` and `transformers==5.16.1`) plus the extra:

```bash
python3.12 -m venv .venv_timestral
source .venv_timestral/bin/activate
pip install -e ".[timestral]"
```

If the main environment is a conda environment or a system Python (not a venv), the second environment can
instead reuse its packages: create it with `<python of the main environment> -m venv --system-site-packages
.venv_timestral` and install only the extra's pin (`timestral==1.0.0`) there.
`--system-site-packages` exposes the packages of the interpreter the environment is created from, so this does not
work on top of a venv.

Run the grids with Timestral arms with the python of this environment: `grid_timestral.yaml`,
`grid_sensitivity_aifs18.yaml` and `grid_sensitivity_refit_covariates.yaml`. `rec_forecasting_benchmark/models/timestral_model.py`
imports `timestral` only when a Timestral model is loaded, so every other arm runs without it.

## CPU and GPU

Each arm config in `config/journal_benchmark/arms/` sets the device it requests (`model_params.device`):

| arms | requested device | without a visible GPU |
|---|---|---|
| `lstm`, `tft`, `patchtst` (`torch_patchtst_*`), `chronos2`, `timestral_*` | `cuda` | fall back to `cpu` |
| `tirex2` | `cpu` (its cuda path builds Triton kernels; see `models/tirex_model.py`) | `cpu` |
| `xgboost` and its variants, `climatology_7d` | `cpu` | `cpu` |
| `lightgbm`, `catboost`, `ridge`, `sarimax`, `seasonal_naive_168` | no device key (library default, cpu) | `cpu` |

`run_benchmark_grid.py --device <device>` overrides the device of every arm whose config has a device parameter;
the device enters the grid hash, so runs with different devices write to different predictions directories.
`--n_threads` (default 1) caps the CPU threads.

The device is recorded per cell, in the `device` column of every prediction row. It is read off the fitted model
(`cell_runner.model_provenance`: the parameters of a torch module, the wrapper's device, or the fitted XGBoost,
LightGBM or CatBoost booster), not taken from the config. `run_environment.json` in each grid directory records the
host, the interpreter, the library versions and the commit.
Families with `require_same_device: true` refuse a contrast between cells fitted on different devices.

## Data root

Every loader reads from one data root with the layout of `docs/data_schema.md` (tree: `data/README.md`). The
README uses `data/`. There is no built-in default; the root is taken from, in this order:

1. `--data_root <dir>` of the entry point;
2. `data_root: <dir>` in the grid file (read by `run_benchmark_grid.py`);
3. the environment variable `BENCHMARK_DATA_ROOT`.

A relative root is resolved against the working directory. Every entry point that reads the data root has
`--data_root`. Most weather entry points read and write under `data/weather_downloads/` by default, independent of
the data root (`docs/data_schema.md`, section Weather downloads); `fetch_inca_reference.py` writes `data/inca/` by default, the analysis
weather of the data root `data/`. Predictions, scores and tuning outputs go to `outputs/` by default; the figure and
evaluation entry points take `--output_dir` (for example `outputs/figures`); the entry points log to the terminal,
and `logs/` is an empty place for redirected logs.

## Tuning results

The tuned grids read the paper's tuning results from `config/journal_benchmark/tuning_results/`; how, and how to use
your own, is in [`tuned_hyperparameters.md`](tuned_hyperparameters.md). The tuned LSTM and PatchTST arms request
`cuda` like their default arms (table above). Each tuned cell records the record's path and sha256 in its cost
record, and both enter the cell's spec hash.

## Model weights

Chronos-2, TiRex-2 and Timestral download their pretrained weights through their packages on first use. The
weights are not part of this repository, and their licences are not the licence of this repository.

| model | package licence | weights licence |
|---|---|---|
| Chronos-2 (`chronos-forecasting`) | Apache-2.0 | see the model card of `amazon/chronos-2` |
| TiRex-2 (`tirex-2`) | Apache-2.0 | see the model card of `NX-AI/TiRex-2` |
| Timestral (`timestral`) | Apache-2.0 | 5M, 123M, 209M: modified MIT licence (see below); 28M: see the model card |

The `LICENSE` file of the Timestral 5M, 123M and 209M model repositories is a modified MIT licence with an
attribution requirement and a limit on the revenue of the company using the weights. Read the licence of each model
before you use its weights.

To try a foundation model on the Quickstart data, uncomment the `chronos2` line in
`config/quickstart/grid_quickstart.yaml` (or add `tirex2` in the same form) and add the model to `--arms` when
scoring. Its weights are downloaded on first use; on a CPU a Chronos-2 cell of the Quickstart takes about a minute.

## MLflow (optional)

MLflow only records results. `run_benchmark_grid.py` logs to MLflow when a tracking URI is given with
`--mlflow_uri` or the environment variable `JOURNAL_MLFLOW_TRACKING_URI`, and `--no_mlflow` is not set. Each cell
logs its identity as tags, its cost and skip counts as parameters and metrics, and its prediction table as an
artifact; no model is logged, registered or served. The experiment name is `mlflow.experiment_name` of the grid,
or `--experiment`. `mlflow` is imported only in that case, so without a URI the `mlflow` extra is not needed. The
local prediction tables under `outputs/predictions/` are written either way.

## Tests

From the repository root, in the main environment with the `test` extra:

```bash
pytest
```

`pyproject.toml` sets the test path (`tests/`, one folder per part of the code) and the import path (`src`,
so tests import `rec_forecasting_benchmark.<module>`). The tests use synthetic or inline data only. Two tests in
`tests/tuning/benchmark_tuning_default_source_test.py` read the git history and skip otherwise: one needs a git
checkout with a commit, the other also a parent of the last commit that changed `src/`.
`tests/communities/community_table_test.py` needs the `git` executable. Writing a prediction cell requires a readable git commit (code provenance), so two tests in
`tests/run/benchmark_grid_test.py` fail outside a git checkout; the same holds for running the benchmark from a
downloaded archive. `tests/run/quickstart_test.py` checks the
Quickstart admission on synthetic data. The CatBoost tests write CatBoost's `catboost_info/` into the working
directory, which `.gitignore` ignores.

## Git checkout and provenance

Results carry the commit of the code that produced them, so the writing entry points need a git checkout:

- `run_benchmark_grid.py` refuses to write a cell when the commit cannot be read (no git, or a tree without git
  history such as a ZIP download). A dirty tree is allowed and recorded as `git_dirty: true`.
- `build_community_table.py` refuses a dirty tree unless `--allow_dirty` is passed, and records the flag; outside a
  git checkout it writes the table with `git_checkout: false` and no commit.
- `run_tuning_study.py` without `--smoke` requires the tuning rule and the search space to be tracked by git and
  unchanged, a clean working tree and a git tag on the checked-out commit; `--mode default_rows` refuses a dirty
  tree without `--smoke`.

Clone the repository rather than downloading an archive:

```bash
git clone <repository URL>
cd rec-forecasting-benchmark
```
