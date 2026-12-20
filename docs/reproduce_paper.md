# Reproducing the paper

Which entry point and grid compute each table and figure of the paper's short-term forecasting benchmark, with the
exact commands of the paper's runs. The commands use the data root `data/` (`docs/setup.md`) and write under
`outputs/` (`outputs/README.md`). The community data of the paper are not part of this repository, so the commands
need your own data in the layout of `docs/data_schema.md`. Terms (arm, tier, cell, origin, roster, family, grid hash)
are defined in [`glossary.md`](glossary.md).

## From data to Table 2

Run from the repository root, in this order:

1. Put the community data, `sites.csv` and `night_producing_generation_share.csv` under `data/`
   ([`data/README.md`](../data/README.md), [`data_schema.md`](data_schema.md)).
2. Site tables: `build_weather_sites.py --data_root data`. The other weather entry points read them.
3. Analysis weather: `fetch_inca_reference.py --start 2023-11-01 --end 2026-09-01`
   ([`data_schema.md`](data_schema.md), section Weather downloads; rerun until it exits with 0).
4. Forecast weather: `download_nwp_provider_archives.py --product aifs --cycle 12 --max_lead 60 --start 2024-12-01
   --end 2026-09-01`, then `build_aifs_forecast_tier.py --data_root data` (same section).
5. Admission: `build_admitted_communities.py --data_root data`; its defaults are the paper's admission and write
   `outputs/admitted_communities.csv` and `outputs/generation_strata.csv`.
6. Cells: `run_benchmark_grid.py --grid <grid> --data_root data` for `grid.yaml`, `grid_timestral.yaml` (in the
   Timestral environment, `docs/setup.md`) and `grid_climatology_7d.yaml`, all under
   `config/journal_benchmark/grids/`. The run prints `predictions directory outputs/predictions/<grid_hash>` (also with
   `--dry_run`); these three grids share one grid hash.
7. Table 2 and the lead-day table: `evaluate_benchmark.py`, once per target, with the commands of section
   [Table 2 and the lead-day table](#table-2-and-the-lead-day-table); `<grid_hash>` is the directory of step 6.

## Paper item to command

Entry points are in `src/scripts/<task>/` (`docs/files.md`), grids in `config/journal_benchmark/grids/`. Rows are in
execution order.

| Item | Command |
|---|---|
| Weather sites (run first, from the repository root) | `build_weather_sites.py --data_root data` |
| Analysis weather download | `fetch_inca_reference.py` |
| Forecast weather downloads | `download_nwp_provider_archives.py`, `download_weather_study_nwp.py` |
| Forecast weather tier (AIFS) | `build_aifs_forecast_tier.py` |
| INCA radiation convention (supplement S2) | `fetch_tawes_reference.py`, `determine_inca_gl_convention.py` |
| Forecast weather comparison | `compare_forecast_weather_products.py`, `compare_aifs_cycles.py` |
| Community admission, generation stratum | `build_admitted_communities.py` (its defaults are the paper's admission) |
| Community table | `build_community_table.py` |
| Benchmark cells | `run_benchmark_grid.py --grid config/journal_benchmark/grids/grid.yaml` |
| Timestral cells | `run_benchmark_grid.py --grid config/journal_benchmark/grids/grid_timestral.yaml` |
| Climatology cells (generation roster of Table 2) | grid `grid_climatology_7d.yaml` |
| Sensitivity cells | grids `grid_sensitivity_aifs18.yaml`, `grid_sensitivity_refit_covariates.yaml` |
| Forecast-weather experiments | grid `grid_raw_aifs.yaml` (uncorrected AIFS tier); MOS arms in `grid.yaml` |
| Tuning (optional: the paper's results are included) | `run_tuning_study.py`, `summarize_tuning_finals.py`, `evaluate_tuning_transfer.py` |
| Tuning pilot | `evaluate_tuning_pilot.py` |
| Tuned cells | grids `grid_tuning.yaml`, `grid_lstm_capacity.yaml` (`docs/tuned_hyperparameters.md`) |
| Default LSTM at the 8-week window of the capacity study | grid `grid_lstm_window_separator.yaml` |
| XGBoost cells of the conference paper this study extends (README, section Citation) | grid `grid_conference.yaml` |
| Scores | `evaluate_benchmark.py` (paper tables), `score_benchmark.py` (quick summary), `evaluate_families.py` |
| Size strata of the tuning tables | `build_size_strata_table.py` (the `--size_strata_csv` of `evaluate_families.py`) |
| Bootstrap intervals and their coverage | `simulate_interval_coverage.py` |
| Absolute and normalised MAE per community | `tabulate_absolute_errors.py`, `--strata_dir` from `stratify_errors.py` |
| Secondary metrics, median nMAE | `build_secondary_metrics.py` (`--normalised_dir` for `nmae_median.csv`) |
| Foundation models against the best trained model per community | `count_fm_vs_best_trained_per_community.py` |
| Origin attrition | `build_origin_attrition.py` |
| SARIMAX convergence check | `sarimax_maxiter_probe.py` |
| Community associations | `correlate_community_properties.py` |
| Error by hour of day and sky class | `stratify_errors.py` (one run per target), `make_error_strata_figure.py` |
| Generation on daylight hours | `measure_night_mask.py`, `evaluate_families.py` with `daylight_roster_families.yaml` |
| Results with and without selected communities | `exclude_communities_sensitivity.py` |
| Null target and outage hours in the training windows | `count_training_null_hours.py` |
| Origins whose analysis weather before the issue was gap-filled | `find_post_issue_fill_origins.py` |
| Community balance profiles | `build_community_balance_profiles.py` |
| Diagnostic figures | `make_evaluation_figures.py`, `make_community_figures.py`, `make_error_strata_figure.py` |

The weather download commands are in `docs/data_schema.md` (section Weather downloads):
`download_nwp_provider_archives.py --product aifs --cycle 12` fetches the runs of the forecast weather tier,
`download_weather_study_nwp.py --product aifs_single --cycles 18` those of `grid_sensitivity_aifs18.yaml`.

The numbers of the paper's tables are in the CSV outputs of these entry points; for example the lead-day table is
`lead_day_profile.csv` and the tuning tables are the `estimates.csv` and `outcomes.csv` of `evaluate_families.py`.
The figure entry points draw plain diagnostic plots of the same tables, not the typeset figures of the paper.
The hardware, operating system, Python and library versions of the paper's runs, and the device of each model, are
in `docs/computational_environment.md`.

## Table 2 and the lead-day table

Table 2 (`roster.csv`) and the lead-day table (`lead_day_profile.csv`) come from `evaluate_benchmark.py`, run once
per target on the cells of `grid.yaml`, `grid_timestral.yaml` and, for generation, `grid_climatology_7d.yaml`. All
grids except `grid_raw_aifs.yaml` and `grid_sensitivity_aifs18.yaml` share one grid hash, so their cells (the tuned
and sensitivity cells of the families included) are in one predictions directory. The roster of consumption is
`seasonal_naive_168`, `ridge`, `xgboost`, `lightgbm`, `catboost`, `tirex2`, `lstm`, `patchtst`, `chronos2`,
`timestral_209m`, `tft` and `sarimax`; generation has `climatology_7d` in place of `sarimax`. `--communities` lists the
community ids of the evaluation: 1 to 23 in the paper; with your data, the admitted `community_id` values of
`outputs/admitted_communities.csv`. `<grid_hash>` is the predictions directory printed by `run_benchmark_grid.py`.

```bash
PYTHONPATH=src python src/scripts/evaluation/evaluate_benchmark.py \
    --predictions_dir outputs/predictions/<grid_hash> --data_root data \
    --admitted_csv outputs/admitted_communities.csv --generation_strata_csv outputs/generation_strata.csv \
    --communities <community_ids> --common_start auto --roster_window 26w \
    --arms seasonal_naive_168 ridge xgboost lightgbm catboost tirex2 lstm patchtst chronos2 timestral_209m tft \
    sarimax \
    --targets consumption --roster_tiers analysis aifs \
    --lead_day_profile_arms xgboost chronos2 timestral_209m tirex2 catboost lstm \
    --control_arm seasonal_naive_168 --output_dir outputs/scores/consumption/common_origins
PYTHONPATH=src python src/scripts/evaluation/evaluate_benchmark.py \
    --predictions_dir outputs/predictions/<grid_hash> --data_root data \
    --admitted_csv outputs/admitted_communities.csv --generation_strata_csv outputs/generation_strata.csv \
    --communities <community_ids> --common_start auto --roster_window 26w \
    --arms seasonal_naive_168 ridge xgboost lightgbm catboost tirex2 lstm patchtst chronos2 timestral_209m tft \
    climatology_7d \
    --targets generation --roster_tiers analysis aifs \
    --lead_day_profile_arms xgboost chronos2 timestral_209m tirex2 catboost lstm \
    --control_arm seasonal_naive_168 --output_dir outputs/scores/generation/common_origins
```

`--roster_tiers analysis aifs` puts both weather tiers into `roster.csv` (the default is the forecast tier only), and
`--lead_day_profile_arms xgboost chronos2 timestral_209m tirex2 catboost lstm` names the six models of the lead-day
table of Supplementary material S5, in the row order of the paper's run (the default is the control only).

The downstream entry points (`build_secondary_metrics.py`, `tabulate_absolute_errors.py`,
`count_fm_vs_best_trained_per_community.py`, `correlate_community_properties.py`,
`exclude_communities_sensitivity.py`, `make_community_figures.py`) read the evaluation tables from
`<scores_dir>/<target>/common_origins/`, the layout of the commands above with `<scores_dir>` = `outputs/scores`:
pass `--scores_dir outputs/scores` (`--sample` names another subdirectory). `make_evaluation_figures.py
--evaluation_dir` takes one such directory. `tabulate_absolute_errors.py` and `build_community_table.py` read
`<data_root>/weather_downloads/community_code_map.csv` by default (`data/…` without `--data_root`;
`exclude_communities_sensitivity.py` takes it as
`--community_code_map_csv`), so `build_weather_sites.py --data_root data` has to run first, from the repository root.

The `sources:` of a families file name grid-hash directories by placeholders such as `outputs/predictions/<grid_hash>`;
pass the directory the grid run printed with `evaluate_families.py --source NAME=PATH` (for example
`--source main=outputs/predictions/<grid_hash>`). The lead-window level `24-72h` of the configs and tables means lead
hours 24 to 71 (`glossary.md`).

`score_benchmark.py` reads only the cells of `--arms` in `--tiers` (plus the cells their alias cells copy), so the
common sample of its report is drawn over these arms.

## Tuning tables (families)

The tuning tables of Supplementary material S4 come from `evaluate_families.py` on the families of
`tuning_families.yaml` (one call per family and community set; the families files are listed in `docs/files.md`):

```bash
PYTHONPATH=src python src/scripts/tuning/build_size_strata_table.py --data_root data \
    --admitted_csv outputs/admitted_communities.csv --output_dir outputs/strata
PYTHONPATH=src python src/scripts/evaluation/evaluate_families.py \
    --families config/journal_benchmark/families/tuning_families.yaml --family tuning_ladder --communities all_scored \
    --source main=outputs/predictions/<grid_hash> --admitted_csv outputs/admitted_communities.csv \
    --size_strata_csv outputs/strata/size_strata_meters_mean_last_prewindow_week.csv \
    --band_coverage tuning_ladder@all_scored=<values> --data_root data --output_dir outputs/families
```

`--denominators_csv` takes a frozen denominator table (`denominators.csv` of `score_benchmark.py`); without it the
denominators are computed from the community series. The `--band_coverage` lines come from
`simulate_interval_coverage.py --family_band --predictions_dir outputs/predictions/<grid_hash> --family <name>
--community_set <set> --output_dir <dir>` (families file `tuning_families.yaml` by default; it reads
the evaluation tables of the commands above), which writes them to `<dir>/band_coverage_args.txt`; `<values>` is
`COVERAGE,MCSE,N_REPS,M,FAMILIES_SHA12,RULE_SHA12` of the family's line there. Each line carries
the first 12 hex digits of the sha256 of the families file and the rule file it was simulated with, and
`evaluate_families.py` refuses a line whose files differ, so simulate after filling the community sets. Without
`--band_coverage` the point estimates and the per-reading intervals are the same, but the simultaneous band stays the
sup-t band: the coverage rule, which replaces it by the Bonferroni band where the simulated coverage is too low, is
then not applied. In the paper only the bands of the XGBoost generation stage ladder met the rule (Supplementary
material S5), so the band limits and readings of `outcomes.csv` need the lines.

## Community sets of the paper's runs

Community lists in the paper configs are placeholders (ids 1 to 3, the synthetic communities). In the paper,
`community_id` n is the community the paper calls Cnn (`docs/id_mapping.md`), and the 23 scored communities are ids
1 to 23. The community sets of the families files were, for both targets unless noted:

| set | community ids |
|---|---|
| `all_scored` | 1 to 23 |
| `early7` (the tuning communities) | consumption 1, 2, 3, 8, 12, 15, 18; generation 1, 2, 3, 8, 15, 18 |
| `late16` | 4, 5, 6, 7, 9, 10, 11, 13, 14, 16, 17, 19, 20, 21, 22, 23 |

The arm-level `communities:` lists of `grid_tuning.yaml`, `grid_lstm_capacity.yaml` and
`grid_lstm_window_separator.yaml` were 1 to 23, except the `*_local` arms, which ran on the tuning communities (the
`early7` set).

## Community table

`build_community_table.py` reads the night share of the generation (local hours 23-02, `night_generation_share`) from
the admission table and the night-producing share from the strata table; it recomputes neither. The authors' table
took `night_generation_share` from the per-metering-point data (not included), so that column, and the community
associations of `correlate_community_properties.py` built on it (not reported in the paper), can differ slightly.
The "Night share" column printed in the paper is `night_producing_generation_share`, which is passed through unchanged.
