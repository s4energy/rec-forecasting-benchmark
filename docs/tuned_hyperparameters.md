# Tuned hyperparameters

The tuned arms of the paper's short-term forecasting benchmark read the transfer records in
`config/journal_benchmark/tuning_results/` (`grid_tuning.yaml`, `grid_lstm_capacity.yaml`). Per model and target,
the tables list the transferred configuration of the hyperparameter stage (`transfer.hp` of the record), which every
community outside the tuning communities receives, next to the default configuration of the arm. A tuning community
receives the configuration of its leave-one-out donor (`loco`), and the local arms the community's own (`local`);
these differ from the transferred one and are in the records. The `fs` arms use the selected features at the default
hyperparameters. LightGBM was not tuned for the paper and has no record; its tuned arms are skipped with status
`tuning_record_missing`.

Defaults are the values of the arm config (`config/journal_benchmark/arms/<type>/<model>_<target>.yaml`); a value
marked with a letter is not set there and is the default named in the notes below the table. Values are rounded
to four significant digits, trailing zeros dropped; the records hold the exact values. Donor and community
numbers are `community_id` values; `community_id` n is the community the paper calls Cnn
(`docs/id_mapping.md`). Trials: trials of the donor's hyperparameter study. Transfer label: the record's
descriptive label of the pre-window read-out of the stage (`tuning_transfer.label_quantities`, thresholds `labels`
of `tuning/tuning_rule.yaml`): `tuning_null` when the own tuning of the tuning communities left a geometric-mean MAE
ratio against the default above 0.98; `transfer_supported` when the donor configuration beat the default in all but
at most two tuning communities and recovered at least half of the local gain (median); `transfer_not_supported`
otherwise. The label routes nothing: the transferred configuration of every record is used.

## Records and tuned grids

The tuning results of the paper are included as transfer records,
`config/journal_benchmark/tuning_results/<label>/transfer_record_<arm>_<target>.json` (labels `main` and
`lstm_capacity`). Each record holds, per tuning community, the selected features, hyperparameters and training
window (`local`), the configuration taken from the leave-one-out donor (`loco`), and the configuration transferred to
every other community (`transfer`). The tuned grids (`grid_tuning.yaml`, `grid_lstm_capacity.yaml`) read these
records by default, so the tuned cells run without repeating the tuning.

```bash
PYTHONPATH=src python src/scripts/benchmark/run_benchmark_grid.py \
    --grid config/journal_benchmark/grids/grid_tuning.yaml --data_root data
PYTHONPATH=src python src/scripts/benchmark/run_benchmark_grid.py \
    --grid config/journal_benchmark/grids/grid_lstm_capacity.yaml --data_root data \
    --tuning_rule config/journal_benchmark/tuning/tuning_rule_lstm_capacity.yaml
```

A cell of a tuned arm is refused unless its community is a tuning community of the record or a transfer community
of the tuning rule. The tuning communities are listed in section Tuning communities. Your own tuning run
(`run_tuning_study.py`, then `evaluate_tuning_transfer.py`) writes its records to `outputs/tuning/<label>/`; point
the `record:` entries of the tuned grids there to use them.

## XGBoost

| parameter | default | consumption | generation |
|---|---|---|---|
| `subsample` | 1.0 | 1.0 | 1.0 |
| `colsample_bytree` | 1.0 | 1.0 | 1.0 |
| `learning_rate` | 0.3 | 0.01528 | 0.0223 |
| `max_depth` | 6 | 10 | 5 |
| `min_child_weight` | 1 (a) | 10.05 | 10.54 |
| `reg_lambda` | 1 | 0.03553 | 74.38 |
| `n_estimators` | 100 | 3872 | 1314 |
| training window | 26w | 26w | 8w |
| donor community | | 3 | 15 |
| transfer label (hp) | | transfer_supported | transfer_supported |
| trials | | 75 | 75 |

(a) XGBoost 3.0.0 default

Features of the transferred configuration:

- consumption: added `total_consumption_lag_48h` (against the arm config).
- generation: added `total_production_mean_24h`, `total_production_mean_48h` (against the arm config).

## CatBoost

| parameter | default | consumption | generation |
|---|---|---|---|
| `learning_rate` | 0.03 (a) | 0.01012 | 0.01123 |
| `depth` | 6 (a) | 8 | 8 |
| `l2_leaf_reg` | 3 (a) | 27.76 | 1.202 |
| `iterations` | 1000 (a) | 1840 | 1535 |
| training window | 26w | 8w | 26w |
| donor community | | 3 | 2 |
| transfer label (hp) | | transfer_not_supported | transfer_supported |
| trials | | 75 | 75 |

(a) CatBoost 1.2.8 default

Features of the transferred configuration:

- consumption: added `total_consumption_lag_48h` (against the arm config).
- generation: added `total_production_mean_24h` (against the arm config).

## LSTM

| parameter | default | consumption | generation |
|---|---|---|---|
| `hidden_size` | 64 | 64 | 64 |
| `batch_size` | 128 | 128 | 128 |
| `max_epochs` | 60 | 60 | 60 |
| `early_stopping_patience` | 8 | 8 | 8 |
| `validation_fraction` | 0.1 | 0.1 | 0.1 |
| `learning_rate` | 0.001 | 0.02328 | 0.007911 |
| `sequence_length` | 168 | 48 | 48 |
| `weight_decay` | 0 (a) | 0.0002959 | 0 |
| training window | 26w | 8w | 8w |
| donor community | | 3 | 15 |
| transfer label (hp) | | tuning_null | transfer_supported |
| trials | | 75 | 75 |

(a) default of `lstm_model.py`

Features of the transferred configuration:

- consumption: the default features of the arm config.
- generation: the default features of the arm config.

## PatchTST

| parameter | default | consumption | generation |
|---|---|---|---|
| `patch_length` | 16 | 16 | 16 |
| `patch_stride` | 8 | 8 | 8 |
| `num_layers` | 2 | 2 | 2 |
| `num_heads` | 4 | 4 | 4 |
| `batch_size` | 64 | 64 | 64 |
| `max_epochs` | 40 | 40 | 40 |
| `early_stopping_patience` | 8 | 8 | 8 |
| `validation_fraction` | 0.1 | 0.1 | 0.1 |
| `context_length` | 336 | 168 | 72 |
| `learning_rate` | 0.001 | 0.0002065 | 0.000314 |
| `dropout` | 0.1 | 0.2312 | 0.3703 |
| `model_dimension` | 64 | 32 | 128 |
| training window | 26w | 26w | 26w |
| donor community | | 15 | 3 |
| transfer label (hp) | | transfer_supported | transfer_supported |
| trials | | 50 | 50 |

Features of the transferred configuration:

- consumption: the default features of the arm config.
- generation: the default features of the arm config.

## LSTM, capacity search

| parameter | default | consumption | generation |
|---|---|---|---|
| `batch_size` | 128 | 128 | 128 |
| `max_epochs` | 60 | 60 | 60 |
| `early_stopping_patience` | 8 | 8 | 8 |
| `validation_fraction` | 0.1 | 0.1 | 0.1 |
| `learning_rate` | 0.001 | 0.005861 | 0.00722 |
| `sequence_length` | 168 | 48 | 24 |
| `weight_decay` | 0 (a) | 0.0002575 | 0.000148 |
| `hidden_size` | 64 | 256 | 64 |
| `num_layers` | 1 | 1 | 1 |
| `dropout` | 0 | 0 (b) | 0 (b) |
| training window | 26w | 8w | 8w |
| donor community | | 15 | 15 |
| transfer label (hp) | | tuning_null | transfer_supported |
| trials | | 75 | 75 |

(a) default of `lstm_model.py`
(b) the record holds the drawn dropout (consumption 0.2545, generation 0.105); dropout acts between
layers only (`lstm_model.py`), so at one layer the effective value is 0

Features of the transferred configuration:

- consumption: the default features of the arm config.
- generation: the default features of the arm config.

The capacity search adds `hidden_size` up to 256, `num_layers` and `dropout` to the search space
(`config/journal_benchmark/tuning/search_space_lstm_capacity.yaml`).

## Tuning communities

Tuning communities of every record (`community_id`, paper code in brackets):
consumption 1 (C01), 2 (C02), 3 (C03), 8 (C08), 12 (C12), 15 (C15), 18 (C18);
generation 1 (C01), 2 (C02), 3 (C03), 8 (C08), 15 (C15), 18 (C18).
In the paper, the transfer communities of a target are all other communities of the evaluation. The tuned
grids and the tuning rules list placeholder communities; to rerun the paper's tuned cells, list these
communities in the arms and in `tuning_communities` / `transfer_communities` of the tuning rule.

## Source

The values are taken from these records (first 16 hex digits of the sha256 of each file):

- `config/journal_benchmark/tuning_results/main/transfer_record_xgboost_consumption.json`: `0efb70609af3159b`
- `config/journal_benchmark/tuning_results/main/transfer_record_xgboost_generation.json`: `4bf1df0142e49791`
- `config/journal_benchmark/tuning_results/main/transfer_record_catboost_consumption.json`: `b7b3bfbcba5810ed`
- `config/journal_benchmark/tuning_results/main/transfer_record_catboost_generation.json`: `da26c5e58220eec6`
- `config/journal_benchmark/tuning_results/main/transfer_record_lstm_consumption.json`: `25ff3e588dc9b092`
- `config/journal_benchmark/tuning_results/main/transfer_record_lstm_generation.json`: `8be6f81101315fa9`
- `config/journal_benchmark/tuning_results/main/transfer_record_patchtst_consumption.json`: `a99237cedcdab594`
- `config/journal_benchmark/tuning_results/main/transfer_record_patchtst_generation.json`: `08138dd2facc7692`
- `config/journal_benchmark/tuning_results/lstm_capacity/transfer_record_lstm_consumption.json`: `805fb861f5c379b8`
- `config/journal_benchmark/tuning_results/lstm_capacity/transfer_record_lstm_generation.json`: `4d37cb710e6e3e74`
