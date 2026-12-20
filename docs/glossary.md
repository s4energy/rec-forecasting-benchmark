# Glossary

Terms of the code, the configs and the output tables. Several names are part of stored cell identifiers or hashes
(arm names, tier values, window labels) and are therefore kept as they are; this page says what they mean.

| term | meaning |
|---|---|
| REC | renewable energy community (EU RED II term); here every community in the data |
| arm | one forecasting model with one configuration, e.g. `xgboost`, `chronos2`, `seasonal_naive_168`; an arm entry of a grid points to its model config `config/journal_benchmark/arms/<type>/<config_stem>_<target>.yaml` |
| arm suffixes | `_nocov` without weather, `_gradonly` radiation only, `_withtemp` temperature added, `_ctx4096`/`_ctx8192` context length, `_fp32` float32 instead of bfloat16 weights, `_mos_d2`/`_mos_d3` trained on forecast weather of lead day 2/3, `_every7`/`_every30` refit every 7 / 30 origins, `_fs_`/`_hp_`/`_cap_` tuned features / tuned hyperparameters / tuned LSTM capacity, `_local`/`_transfer` own tuned configuration / transferred one, `_level` adds 24 h and 48 h rolling means, `_mse` squared-error objective |
| target | `consumption` or `generation` of a community; in the model frame and the arm configs `total_consumption` and `total_production` (production = generation, the feed-in) |
| tier | the weather input of a cell: `analysis` = GeoSphere INCA analysis (observed weather), `aifs` = ECMWF AIFS forecast weather (the forecast tier), `aifs18` = the AIFS 18 UTC variant |
| `grad`, `temp` | weather columns: global horizontal irradiance in W/m² (INCA short name; called GL, GHI or ssrd in some weather code) and 2 m air temperature in °C |
| window | training window of a cell: `26w` = the 26 weeks before the origin, `8w` = 8 weeks, `all` = all history |
| normalisation | `raw` = kWh as stored; `per_meter` = the target is divided by the median reporting meter count of the 168 h before the origin for fitting, and the prediction multiplied back |
| origin | forecast start, local midnight (Europe/Vienna) of day D−1; the forecast covers lead hours 0 to 71 after it |
| issue time | 03:00 Europe/Vienna on day D, when the forecast is used; lead day 1 (hours 0–23) is already past then |
| lead day | lead hours 0–23 = day `1`, 24–47 = `2`, 48–71 = `3`; the label `24-72h` means lead hours 24 to 71 (days 2 and 3, the primary window) |
| cell | one community × target × arm × tier × window × normalisation × seed; id `community{id}_{target}_{arm}_{tier}_{window}_{normalisation}_seed{n}`, one prediction table each |
| alias cell | a weather-free arm (e.g. `seasonal_naive_168`) listed in a forecast tier: no own run, its analysis-tier cell is reused (`cell_index.csv`, status `alias`) |
| grid | YAML file that declares arms, tiers, windows, communities and the evaluation window; `run_benchmark_grid.py` runs its cells |
| grid hash | 16 hex digits over the grid keys that decide predictions, the evaluation window and the device; names the predictions directory `outputs/predictions/<grid_hash>/`, printed by `run_benchmark_grid.py` (also with `--dry_run`) |
| spec hash | 16 hex digits over everything that decides one cell's predictions (grid keys, arm entry, arm config text, window, normalisation, device, tuned parameters); a stored table with another spec hash is moved to `quarantine/` |
| roster | the models compared in the roster table `roster.csv` (`--arms` of the scoring entry points, at the training window `--roster_window`) |
| reference arm (scoring "control") | the denominator of every ratio, `--control_arm` of the scoring entry points: `seasonal_naive_168` in the paper; called `reference` in figures and error strata |
| grid `control_arm` | a different use of the word: the arm that also runs the window and normalisation variants (`control_family`) of a grid (`xgboost`) |
| families `control:` | a third use: the comparison selector of a contrast template in a families file (e.g. `xgboost@aifs`) |
| family | a declared set of cell selectors and contrasts in `config/journal_benchmark/families/*.yaml`, evaluated by `evaluate_families.py` on its own common sample |
| common sample | the (community, target, origin) keys that every cell of a comparison produced and none failed at; every contrast is scored on it |
| failed origin | an origin whose fit or prediction failed after one retry: stored with NaN prediction and `failed=True`, no substitute value, and removed from every contrast it enters |
| pooled R² | `1 − Σ(truth − prediction)² / Σ(truth − mean)²` over all (origin, hour) pairs, not a mean of per-origin values |
| MASE | mean absolute scaled error: MAE of a model divided by a fixed denominator per (community, target), the in-sample MAE of the weekly seasonal naive (value at t − 168 h) over the denominator window 2024-12-01 to 2025-02-27 (local days, `scoring_io.DENOMINATOR_WINDOW`); a community-target below the floor of `denominators.csv` is not reported. A MASE ratio between two models of one community equals their MAE ratio, because the denominator cancels |
| nMAE | MAE as percent of the community's mean truth over the evaluated hours (absolute error table) |
| nRMSE | RMSE divided by the community's mean over the denominator window (same window as the MASE denominator); a ratio, not a percent |
| community id | integer `community_id`, the row of the community in `sites.csv`; in the paper's runs id n is the community the paper calls Cnn (`docs/id_mapping.md`) |
| community code | `community_code` of the data files (`S01`, … in the synthetic set) |
| generation stratum | `pv` or `mixed` per community, from the night-producing generation share (`docs/data_schema.md`) |
| size strata, error strata | other splits: community size class (`build_size_strata_table.py`), and error by local hour and daily sky class (`stratify_errors.py`) |
| night mask | daylight filter of generation contrasts: hours with solar zenith below 85° at the hour centre (`measure_night_mask.py`); a check, the primary contrasts use all hours |
| tuning communities, transfer communities | the communities the hyperparameters were tuned on (`early7` in the families files) and those that receive the transferred configuration (`late16`); the names carry the sizes of the paper's consumption sets, the paper's lists are in `docs/reproduce_paper.md` (section Community sets) and the shipped configs hold placeholders |
| transfer record | JSON per tuned arm and target under `config/journal_benchmark/tuning_results/`: the `local` configuration of each tuning community, its leave-one-community-out donor configuration (`loco`) and the `transfer` configuration of every other community (`docs/tuned_hyperparameters.md`) |
