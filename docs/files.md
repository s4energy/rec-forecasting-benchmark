# Files

What each file of the short-term forecasting benchmark repository is for, grouped by directory. Under a heading that
names a folder, paths are relative to that folder; elsewhere they are relative to the repository root.

## Top level

- `README.md`: scope, contents, installation, Quickstart, layout, documentation index, licence, citation.
- `LICENSE`: Apache License 2.0.
- `NOTICE`: copyright and attribution notice of the Apache licence.
- `pyproject.toml`: package metadata, pinned dependencies, the `mlflow`, `test` and `timestral` extras, pytest paths.
- `.gitignore`: keeps caches, environments and the contents of `data/`, `outputs/` and `logs/` out of git.

## data, outputs, logs

- `data/README.md`: directory tree of the data root and the expected input files; schema in `docs/data_schema.md`.
- `data/*/.gitkeep`: placeholders that keep the directories of the data root (`communities/`, `inca/`, `aifs_tier/`,
  `aifs_tier_raw/`, `weather_downloads/`) in git.
- `outputs/README.md`: the default output places and the files the Quickstart writes there.
- `outputs/`: place for run outputs (predictions, scores, figures, tuning); empty in the repository, contents ignored
  by git; `outputs/*/.gitkeep` keep its directories.
- `logs/`: place for log files; empty in the repository, contents ignored by git; `logs/.gitkeep` keeps it.

## `docs/`

- `setup.md`: environments, CPU and GPU, data root, tuning results, model weights and their licences, optional
  MLflow, tests, git requirement of the grid runner.
- `reproduce_paper.md`: the numbered path from the data to the paper's results, paper item to command, the
  commands of the roster, lead-day and tuning tables, the community sets of the paper's runs.
- `files.md`: this list.
- `data_schema.md`: columns, units and time conventions of the input files under the data root, the input and rule
  of the `pv` / `mixed` generation stratum, the columns of the prediction tables and the weather downloads.
- `glossary.md`: the terms of the code, configs and output tables (arm, tier, cell, origin, …).
- `id_mapping.md`: how the integer `community_id` relates to `community_code` and `sites.csv`.
- `computational_environment.md`: hardware, operating system, Python and library versions and the device per
  model of the paper's runs, from their environment and cost records.
- `tuned_hyperparameters.md`: the included tuning results (transfer records, tuned grids) and the transferred
  tuned values per model and target next to the defaults, taken from the records in
  `config/journal_benchmark/tuning_results/`.

## `config/`

- `example_community.yaml`: template for the description of one community (placeholders only).
- `quickstart/grid_quickstart.yaml`: Quickstart grid, three synthetic communities, two weeks, three cheap arms.

### `config/journal_benchmark/grids/`

- `grid.yaml`: main benchmark grid: the trained models, Chronos-2 and TiRex-2 on the
  analysis and AIFS tiers, and the MOS arms (generation, AIFS tier only); Timestral is in `grid_timestral.yaml`.
- `grid_raw_aifs.yaml`: XGBoost, Chronos-2 and TiRex-2 on the AIFS tier without
  post-processing (seed 1).
- `grid_timestral.yaml`: Timestral sizes, context lengths, weather-free foundation
  models and the Chronos-2 fp32 control.
- `grid_sensitivity_aifs18.yaml`: selected arms on the AIFS 18 UTC tier.
- `grid_sensitivity_refit_covariates.yaml`: refit cadence and covariate-set
  sensitivity arms.
- `grid_tuning.yaml`: tuned tree, LSTM and PatchTST arms (local and transferred
  configuration), read from `tuning_results/main/`.
- `grid_lstm_capacity.yaml`: LSTM with the tuned capacity configuration, read from
  `tuning_results/lstm_capacity/`.
- `grid_lstm_window_separator.yaml`: default LSTM at the 8-week window of the tuned
  LSTM.
- `grid_climatology_7d.yaml`: seven-day climatology reference arm.
- `grid_conference.yaml`: XGBoost configuration of the conference paper this study
  extends (Enne et al., SpliTech 2026).

### `config/journal_benchmark/arms/`

One model config per arm and target, `<config_stem>_<target>.yaml`, in a folder per model type. The grids find them
through `arm_config_pattern: config/journal_benchmark/arms/*/{config_stem}_{target}.yaml`; the `*` is the model-type
folder, so it appears neither in an arm entry nor in a spec hash.

- `baselines/seasonal_naive_{consumption,generation}.yaml`: weekly seasonal naive
  (value at t−168 h).
- `baselines/climatology_7d_generation.yaml`: seven-day climatology of each local clock
  hour.
- `baselines/ridge_{consumption,generation}.yaml`: ridge regression on the tree-arm
  features.
- `baselines/sarimax_consumption.yaml`: SARIMAX with exogenous weather and calendar
  features.
- `trees/xgboost_{consumption,generation}.yaml`: XGBoost.
- `trees/xgboost_{conference,level,mse}_{consumption,generation}.yaml`: XGBoost
  variants.
- `trees/lightgbm_{consumption,generation}.yaml`: LightGBM.
- `trees/catboost_{consumption,generation}.yaml`: CatBoost.
- `trees/catboost_withtemp_generation.yaml`: CatBoost generation with temperature added.
- `neural/lstm_{consumption,generation}.yaml`: sequence LSTM.
- `neural/lstm_withtemp_generation.yaml`: LSTM generation with temperature added.
- `neural/tft_{consumption,generation}.yaml`: Temporal Fusion Transformer.
- `neural/torch_patchtst_{consumption,generation}.yaml`: PatchTST-style transformer.
- `foundation/chronos2_*.yaml`: Chronos-2 zero shot; `nocov`, `fp32` and `gradonly`
  (radiation only).
- `foundation/tirex2_*.yaml`: TiRex-2 zero shot, with weather, without (`nocov`),
  radiation only.
- `foundation/timestral_*.yaml`: Timestral 5M, 28M, 123M and 209M zero shot, with and
  without weather, longer contexts (`ctx4096`, `ctx8192`) and radiation only.

### `config/journal_benchmark/families/`

Each file declares families of cell contrasts that `evaluate_families.py` evaluates.

- `roster_families.yaml`: RMSE roster, control variants, window, normalisation, raw
  AIFS, MOS.
- `tuning_families.yaml`: tuning ladders, leave-one-out check, tuned against
  zero-shot.
- `nets_seed_spread_families.yaml`: tuning ladder of the nets on model seeds 2, 3
  and 1–3.
- `lstm_capacity_families.yaml`: what the LSTM capacity search adds, per tier and
  seeds.
- `sensitivity_families.yaml`: AIFS 18 UTC, refit cadence, radiation only, added
  temperature.
- `fm_fair_families.yaml`: foundation models with and without weather against the
  naive.
- `fm_controls_families.yaml`: Timestral context-length and Chronos-2 precision
  controls.
- `daylight_roster_families.yaml`: generation roster on all hours and on daylight
  hours.
- `tuned_nets_vs_zero_shot_families.yaml`: tuned LSTM and PatchTST against
  Chronos-2.
- `tuned_vs_timestral_families.yaml`: tuned models against Timestral 209M and
  Chronos-2.

### `config/journal_benchmark/tuning/`

- `tuning_rule.yaml`: rule of the hyperparameter tuning (cut, windows, seeds, budget);
  its `reference: all_23_admitted` names the admitted communities of the paper run.
- `tuning_rule_lstm_capacity.yaml`: rule of the LSTM capacity study.
- `search_space_*.yaml`: search space per arm of the tuning protocol (XGBoost,
  LightGBM, defined but not tuned for the paper, CatBoost, LSTM, LSTM capacity, PatchTST).

### `config/journal_benchmark/tuning_results/`

- `main/transfer_record_*.json`: tuning results of the paper (transfer
  records, `transfer_record_<arm>_<target>.json`) for XGBoost, CatBoost, LSTM and PatchTST, both targets; read by
  `grid_tuning.yaml`.
- `lstm_capacity/transfer_record_lstm_{consumption,generation}.json`: tuning
  results of the LSTM capacity study; read by `grid_lstm_capacity.yaml`.

## `src/rec_forecasting_benchmark/`

- `feature_engineering.py`: lag, rolling-mean and calendar features named in the arm configs.
- `modeling.py`: recursive multi-step prediction for the tabular arms (tree models, ridge).
- `model_loading.py`: reads a model config and builds the model class it names.
- `nwp_forecast_tier.py`: turns the archived AIFS point series into the forecast weather tier.

### `src/rec_forecasting_benchmark/benchmark/`

- `__init__.py`: package of the benchmark code, in five subpackages by task.
- `*/__init__.py`: one-line description of each subpackage.

### `src/rec_forecasting_benchmark/benchmark/run/`

- `data_loading.py`: loaders of community targets, analysis weather and forecast tier.
- `grid.py`: cell enumeration (community × target × arm × tier × window × normalisation ×
  seed).
- `cell_runner.py`: runs one cell over every origin of the evaluation window.
- `masks.py`: outage mask, null weather days and forecast gap days.
- `invariants.py`: common sample, leakage-by-substitution and seed-determinism checks.
- `training_weather.py`: training-history weather taken from the forecast tier.
- `weather_repair.py`: fills the holes of the analysis weather before any arm sees it.
- `forecast_postprocessing.py`: diurnal shape and rolling bias corrections of the forecast
  tier.
- `persistence.py`: one Parquet per cell (the stored predictions) and the optional MLflow run.
- `provenance_writer.py`: code state and the JSON provenance sidecar of output directories.
- `synthetic_data.py`: synthetic community series, sites, analysis weather and forecast tier.
- `training_null_hours.py`: null target hours and outage hours inside the training windows.
- `post_issue_weather_fill.py`: origins whose weather gap repair used values after the issue.

### `src/rec_forecasting_benchmark/benchmark/scoring/`

- `scoring.py`: scoring of the prediction tables (MASE, common sample, denominators).
- `scoring_io.py`: reads the prediction cells (filtered by arm and tier), the denominators
  and the weather blocks for the scoring entry points.
- `inference.py`: effect estimates (ratios to the control, weather cost, lead days).
- `intervals.py`: four interval methods for the mean of the community log ratios.
- `coverage_simulation.py`: coverage simulation of the interval methods.
- `evaluation_io.py`: reads the cells of chosen communities and the common start.
- `evaluation_comparison.py`: compares an evaluation with one that differs in its common
  start.
- `family_evaluation.py`: evaluation of declared families of cell selectors.
- `breakdown.py`: descriptive breakdowns of the estimates.
- `secondary_metrics.py`: secondary metrics (AvgRelRMSE, R², median nMAE) of the roster.
- `absolute_error_table.py`: absolute and normalised MAE per community and model.
- `monthly_scores.py`: pooled R² per community, target, arm, tier and month.
- `monthly_mase_skill.py`: MAE, MASE and skill against the weekly naive per month.
- `error_strata.py`: error against a reference arm by local hour and daily sky class.
- `night_mask.py`: night-hour daylight-mask measurement of generation contrasts.

### `src/rec_forecasting_benchmark/benchmark/tuning/`

- `tuning.py`: tuner, one Optuna study per community × arm × target × stage.
- `tuning_windows.py`: windows, truncated inputs and rule file of the tuning.
- `tuning_record.py`: study record, journal handling and per-origin cache of the tuner.
- `tuning_transfer.py`: ratio matrix, transfer rule, leave-one-out read-out, transfer
  record.
- `tuning_pilot.py`: read-outs of the tuning pilot (range finding, trial budget, thinning).
- `tuning_finals_summary.py`: one-row-per-unit summary of the final tuning studies.
- `tuned_parameters.py`: merges a tuning record into an arm's model config.

### `src/rec_forecasting_benchmark/benchmark/communities/`

- `origin_attrition.py`: origin attrition per exclusion rule from the stored skip
  records.
- `community_profile.py`: descriptive statistics of the communities and their first
  trainable origin.
- `community_table.py`: descriptive table of the admitted communities (CSV).
- `community_associations.py`: rank associations of community properties and results.
- `community_balance.py`: seasonal and hourly balance of consumption and feed-in.
- `community_exclusion.py`: headline results without selected communities.

### `src/rec_forecasting_benchmark/benchmark/figures/`

- `community_figures.py`: per-community ratio strips.
- `evaluation_figures.py`: diagnostic figures (forest, lead day, heatmap, coverage, hourly
  error).

### `src/rec_forecasting_benchmark/models/`

- `BaseModel.py`: base class of all arms and the tree models (XGBoost, LightGBM, CatBoost).
- `seasonal_naive_model.py`: seasonal naive forecast.
- `climatology_model.py`: seven-day climatology reference.
- `linear_regression_model.py`: ridge regression on the tree-arm feature matrix.
- `sarimax_model.py`: SARIMAX with exogenous weather and calendar features.
- `lstm_model.py`: sequence-to-sequence LSTM.
- `temporal_fusion_transformer_model.py`: Temporal Fusion Transformer.
- `patch_tst_model.py`: direct multi-step PatchTST-style transformer.
- `chronos_model.py`: Chronos-2 zero shot.
- `tirex_model.py`: TiRex-2 zero shot (runs on the CPU).
- `timestral_model.py`: Timestral zero shot.

### `src/rec_forecasting_benchmark/data_preprocessing/`

- `train_test_split.py`: blanks engineered target features inside the test window.
- `clear_sky.py`: clear-sky irradiance (Ineichen) at a site, used by the weather code.

### `src/rec_forecasting_benchmark/utils/`

- `cpu_threads.py`: caps the CPU threads of the numerical libraries.
- `time_windows.py`: timestamp coercion helpers.
- `cli_lists.py`: list flags that take space- and comma-separated items.

### `src/rec_forecasting_benchmark/weather_study/`

- `__init__.py`: package of the weather downloads, the forecast-weather comparison and the
  INCA radiation convention check.
- `common.py`: site list, atomic writes, the GeoSphere licence and the per-file provenance
  sidecar.
- `nwp_raw.py`: raw point archive of the global NWP products at the weather sites.
- `radiation.py`: radiation of every NWP product as a mean flux over its interval.
- `tawes.py`: station series of the TAWES network (stations, stamp convention, hourly means).
- `references.py`: clear-sky centroid shift and hourly windows of the INCA radiation check.
- `forecast_weather_choice.py`: open NWP products turned into a forecast tier and scored.
- `nwp_cycle_comparison.py`: AIFS 18 UTC against 12 UTC run of the previous day.

## `src/scripts/`

Entry points, one folder per task. Run from the repository root with `PYTHONPATH=src`; `--help` lists the options
of each.

- `*/__init__.py`: one-line description of each folder.

### `src/scripts/data/`

Community data: synthetic data, admission, community table and balance profiles.

- `make_synthetic_data.py`: writes a synthetic input set in the layout of the data root.
- `build_admitted_communities.py`: community admission and the generation stratum.
- `build_community_table.py`: descriptive table of the admitted communities as CSV.
- `build_community_balance_profiles.py`: seasonal × hourly balance profiles per community.

### `src/scripts/weather/`

Weather inputs: sites, downloads, the AIFS forecast tier and the weather comparisons.

- `build_weather_sites.py`: site tables and the community code map from `sites.csv`.
- `fetch_inca_reference.py`: downloads the INCA analysis at the sites (into `data/inca/`).
- `fetch_tawes_reference.py`: downloads the TAWES station series near the sites.
- `determine_inca_gl_convention.py`: INCA radiation convention (value at the hour or mean over the
  preceding hour) against the TAWES stations.
- `download_nwp_provider_archives.py`: point series from the open NWP archives (IFS, AIFS, GFS).
- `download_weather_study_nwp.py`: point values of one NWP product per run, with provenance.
- `build_aifs_forecast_tier.py`: builds the AIFS forecast weather tier per site.
- `compare_forecast_weather_products.py`: open NWP products against INCA.
- `compare_aifs_cycles.py`: AIFS 12 UTC against 18 UTC of the previous day, against INCA.
- `find_post_issue_fill_origins.py`: origins whose weather was gap-filled after the issue.

### `src/scripts/benchmark/`

Running and auditing the benchmark grid.

- `run_benchmark_grid.py`: runs the cells of a grid and writes one table per cell.
- `audit_grid_cells.py`: checks stored cells against the current spec hash.
- `count_training_null_hours.py`: null and outage hours in the training windows.
- `sarimax_maxiter_probe.py`: SARIMAX convergence by optimiser iteration limit.

### `src/scripts/tuning/`

Hyperparameter tuning.

- `run_tuning_study.py`: one tuning study, the library-default rows, or the identity check.
- `evaluate_tuning_pilot.py`: read-outs of the tuning pilot.
- `evaluate_tuning_transfer.py`: check cells and transfer evaluation of a tuned arm.
- `build_size_strata_table.py`: size stratum variable per community, the `--size_strata_csv` of
  `evaluate_families.py`.
- `summarize_tuning_finals.py`: summary of the final tuning studies of one label.

### `src/scripts/evaluation/`

Scoring and evaluation of the stored predictions, and the result tables.

- `score_benchmark.py`: scores the prediction tables and reports the effect estimates.
- `evaluate_benchmark.py`: evaluation of chosen communities with interval methods and breakdowns.
- `evaluate_families.py`: evaluates the families of a families YAML.
- `simulate_interval_coverage.py`: coverage of the interval methods.
- `measure_night_mask.py`: daylight-mask measurement of generation contrasts.
- `stratify_errors.py`: error of arm pairs by local hour and daily sky class.
- `build_secondary_metrics.py`: secondary metrics and median nMAE as CSV.
- `tabulate_absolute_errors.py`: absolute and normalised MAE per community and model as CSV.
- `count_fm_vs_best_trained_per_community.py`: foundation models against the best trained model
  per community, as CSV.
- `exclude_communities_sensitivity.py`: headline results without selected communities.
- `build_origin_attrition.py`: origin attrition per exclusion rule as CSV.
- `correlate_community_properties.py`: Spearman associations of properties and results.

### `src/scripts/figures/`

Plain diagnostic plots of the CSV outputs.

- `make_evaluation_figures.py`: forest, lead-day, distribution and month heatmap figures.
- `make_community_figures.py`: per-community ratio strips.
- `make_error_strata_figure.py`: error by local hour of day per target.

## `tests/`

Run with pytest (section Tests of the docs file `setup.md`). The folders follow the code they test; they have no
`__init__.py`, and a test that imports helpers of another test sits in the same folder.

- `run/` (grid, cells, devices, persistence, provenance, weather repair and post-processing, synthetic data,
  Quickstart): `benchmark_grid_test.py`, `device_provenance_test.py`,
  `forecast_postprocessing_test.py`, `post_issue_weather_fill_test.py`,
  `provenance_writer_test.py`, `quickstart_test.py`, `synthetic_data_test.py`.
- `scoring/` (scoring, evaluation, intervals and coverage, secondary metrics, error strata, family files):
  `absolute_error_table_test.py`, `benchmark_coverage_simulation_test.py`,
  `benchmark_evaluate_targets_test.py`, `benchmark_evaluate_test.py`,
  `benchmark_nets_seed_spread_test.py`, `benchmark_secondary_metrics_test.py`,
  `benchmark_sensitivity_families_test.py`,
  `benchmark_tuned_nets_vs_zero_shot_families_test.py`,
  `benchmark_tuned_vs_timestral_families_test.py`, `benchmark_window_sensitivity_test.py`,
  `count_fm_vs_best_trained_test.py`, `error_strata_test.py`,
  `evaluate_roster_tiers_test.py`, `score_benchmark_denominators_test.py`,
  `scoring_io_read_filter_test.py`, `stratify_errors_selection_test.py`.
- `tuning/` (tuning default source, shipped tuning results, size strata table):
  `benchmark_tuning_default_source_test.py`, `build_size_strata_table_test.py`,
  `tuning_results_test.py`.
- `communities/` (community profile, table, associations, exclusion, origin attrition):
  `community_associations_test.py`, `community_exclusion_test.py`,
  `community_profile_test.py`, `community_table_test.py`,
  `origin_attrition_test.py`.
- `figures/` (evaluation and community figures): `community_figures_test.py`,
  `evaluation_figures_forest_test.py`, `evaluation_figures_test.py`.
- `weather/` (weather downloads, NWP cycle comparison, radiation, TAWES, INCA convention):
  `determine_inca_gl_convention_test.py`, `download_nwp_provider_archives_test.py`,
  `fetch_inca_reference_test.py`, `nwp_cycle_comparison_test.py`,
  `weather_study_radiation_test.py`, `weather_study_tawes_grouped_station_test.py`.
- `models/` (model wrappers and features): `chronos_point_column_test.py`,
  `feature_engineering_resolution_test.py`.
- `utils/` (CPU thread limits): `cpu_threads_test.py`.
