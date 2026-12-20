# Short-term generation and demand forecasting for renewable energy communities: a benchmark experiment with time-series foundation models and forecast weather

Code of the paper of the same title: a benchmark of short-term (72-hour) forecasts of the consumption and generation
of renewable energy communities (RECs). Statistical, machine-learning and deep-learning models trained per community are
compared with the zero-shot foundation models Chronos-2, TiRex-2 and Timestral, each with analysis and with forecast
weather; the code writes every number of the paper's tables and figures as CSV.

## Contents

Included: the code and configs of the paper's runs, its tuning results, the weather downloaders and a synthetic data
generator in the input layout. Not included: the community data (metering data), the weather data (public sources,
fetched by the included scripts; the site coordinates are not published), the paper's results, the per-metering-point
step of the generation stratum (`docs/data_schema.md`), tests that need the original data, and the typesetting of
tables and figures. Terms (arm, tier, cell, origin, …): `docs/glossary.md`.

## Installation

Python 3.12 on Linux x86_64; Timestral needs a second environment (`docs/setup.md`). Writing cells needs a git
checkout, so clone. Run `pytest` and the entry points (with `PYTHONPATH=src`) from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

## Quickstart

The Quickstart runs the pipeline on synthetic data: three communities, two weeks of origins and three cheap models
(`seasonal_naive_168`, `ridge`, `xgboost`) with analysis and forecast weather, ratios against `seasonal_naive_168`
(`--control_arm`). It takes about two minutes on one CPU core.

1. Generate the synthetic data into `data/` (2024-01-01 to 2026-01-31, seed 1), including the generation-stratum
   input `night_producing_generation_share.csv`; community `S03` has night generation and becomes `mixed`.

   ```bash
   PYTHONPATH=src python src/scripts/data/make_synthetic_data.py --output_dir data
   ```

2. Admit the communities. The evaluation window is the one of the Quickstart grid, and `--min_origins` is lowered
   to fit its 14 issue days; every other criterion keeps its default.

   ```bash
   PYTHONPATH=src python src/scripts/data/build_admitted_communities.py --data_root data \
       --night_producing_share_csv data/night_producing_generation_share.csv \
       --evaluation_start 2026-01-01 --evaluation_end 2026-01-14 --min_origins 10 \
       --output_csv outputs/admitted_communities.csv --generation_strata_csv outputs/generation_strata.csv
   ```

   Expected: `admitted: 3 for consumption, 3 for generation` and `strata: {'pv': 2, 'mixed': 1}`.

3. Run the grid, `config/quickstart/grid_quickstart.yaml`: 30 cells, plus 6 alias cells of the weather-free
   seasonal naive model in the forecast-weather tier. `--dry_run` lists the cells without running them.

   ```bash
   PYTHONPATH=src python src/scripts/benchmark/run_benchmark_grid.py \
       --grid config/quickstart/grid_quickstart.yaml --data_root data --no_mlflow
   ```

   Expected: every row of the closing table has status `run`, 14 origins, 14 scored and 0 failed.

4. Score the cells with `score_benchmark.py`, the quick summary of all admitted communities.

   ```bash
   PYTHONPATH=src python src/scripts/evaluation/score_benchmark.py --predictions_dir outputs/predictions \
       --admitted_csv outputs/admitted_communities.csv --output_dir outputs/scores --roster_window 26w \
       --arms seasonal_naive_168 ridge xgboost --data_root data
   ```

   Expected: `outputs/scores/summary.md` and its tables (`outputs/README.md`), e.g. `roster.csv`: MASE ratio of
   each model to `seasonal_naive_168`, lead hours 24–71, forecast weather. Synthetic numbers: they show that the
   pipeline runs, not the paper's results or forecast skill on real data.

Before you use your own data, remove the synthetic files from `data/` and the Quickstart outputs from `outputs/`. A
foundation model is added as in `docs/setup.md`, section Model weights.

## Reproducing the paper

`docs/reproduce_paper.md` gives the numbered path from the data to Table 2 and the exact commands of the paper's
runs. Table 2 comes from `evaluate_benchmark.py` (per target, with interval methods and breakdowns), not from the
quick `score_benchmark.py` of the Quickstart.

## Repository layout

```
config/    grids, model configs, families, tuning rules and tuning results of the paper; Quickstart grid
data/      data root (empty; data/README.md lists the expected files)
logs/      place for redirected run logs (empty)
outputs/   default place of predictions, scores, tuning outputs and figures (empty; outputs/README.md)
src/       library code (src/rec_forecasting_benchmark/) and entry points by task (src/scripts/<task>/)
tests/     test suite, one folder per part of the code
```

## Documentation

- `docs/glossary.md`: the terms of the code, configs and tables.
- `docs/setup.md`: environments, Timestral, CPU and GPU, data root, model weights, MLflow, tests, git.
- `docs/reproduce_paper.md`: path from the data to Table 2, paper item to command, the paper's commands.
- `docs/data_schema.md`: input and prediction tables, units, time conventions, generation stratum, weather downloads.
- `docs/id_mapping.md`: community ids and their relation to `sites.csv` and the paper's codes.
- `docs/tuned_hyperparameters.md`: the included tuning results, tuned values next to the defaults.
- `docs/computational_environment.md`: hardware, operating system and library versions of the paper's runs.
- `docs/files.md`: what each file of the repository is for.

## Licence

Apache License 2.0, see `LICENSE` and `NOTICE`. `TimeoutSymlinkLock` in
`src/rec_forecasting_benchmark/benchmark/tuning/tuning_record.py` is adapted from optuna (MIT licence, Copyright (c) 2018 Preferred
Networks, Inc.); its licence notice is reproduced above the class.

The pretrained weights of Chronos-2, TiRex-2 and Timestral are not part of this repository and have their own
licences; Timestral 5M, 123M and 209M: modified MIT licence with attribution and revenue limit (`docs/setup.md`).

## Citation

The paper is submitted to *Energy* and not yet published. Until it is, please cite it as:

```bibtex
@unpublished{lackner_short_term_energy_community_forecasting,
  author = {Lackner, Maximilian and Enne, Isabella and Eibner, Markus and Priebe, Torsten},
  title  = {Short-term generation and demand forecasting for renewable energy communities: a benchmark experiment
            with time-series foundation models and forecast weather},
  note   = {Submitted to Energy},
  year   = {2026}
}
```

The study extends the conference paper I. Enne, M. Lackner, F. Kovac and T. Priebe, "Scalable 72-Hour Generation and
Demand Forecasting for Renewable Energy Communities", SpliTech 2026, IEEE, doi:10.23919/SpliTech70133.2026.11685440;
`config/journal_benchmark/grids/grid_conference.yaml` holds its XGBoost configuration.

## Use of AI assistance

The code, tests and documentation were written with the help of Claude (Anthropic), used as a coding
assistant through Claude Code. The authors specified the methods, reviewed the code and are responsible
for it. Correctness was checked by the test suite in `tests/`. Table 2 and the lead-day table of the paper (all six
models) were recomputed with this code from the stored predictions of the original runs; the recomputed tables are
byte-identical to those of the original evaluation. The tuned configurations that this code reads from the
included tuning results are identical to those the paper's tuned cells were fitted with.
