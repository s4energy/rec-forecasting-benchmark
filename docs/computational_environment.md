# Computational environment of the paper's runs

All results of the paper's short-term forecasting benchmark were computed on one workstation. Every value below
names its source: either a record written at run time, or a reading on the workstation, marked "read on the
workstation". The records themselves are not part of this repository; this code writes records of the same format
for your own runs.

## Sources

- **Environment record** `run_environment.json`, written by `persistence.write_run_environment`: one per predictions
  directory of a grid, per tuning check-cell block and per tuning default-row tier. It holds the Python version, the
  platform string (kernel and C library), the versions of 16 libraries (`PROVENANCE_PACKAGES` in `persistence.py`)
  and the commit. Every run rewrites it and appends the record it replaces to `previous_environments`.
- **Cost record**, block `cost` of the sidecar `<cell_id>.json` that `persistence.write_cell` writes for every cell:
  `device` (read off the fitted model), `n_threads`, `fit_seconds`, `predict_seconds`.
- **Study record** of a tuning search (`tuning_record.py`): `device` and commit, no library versions.
- **Readings on the workstation**: `lscpu`, `free`, `/proc/meminfo`, `nvidia-smi`, `/etc/os-release`,
  `uname -r` and the Slurm configuration.

The environment records used below are all records of the paper's prediction grids, tuning check cells and tuning
default rows (section Runs). All of them name one and the same host, the workstation described here.

## Hardware

Read on the workstation.

| component | value |
|---|---|
| CPU | Intel Core i7-14700K, 1 socket, up to 5.6 GHz (`lscpu`) |
| cores | 20: 8 performance cores with 2 threads each, 12 efficiency cores with 1 thread each |
| threads (logical CPUs) | 28 (`lscpu`) |
| main memory | 62.6 GiB visible to the operating system (`MemTotal` 65,606,356 kB; `free -m`: 64,068 MiB) |
| swap | 8 GiB (`free -m`: 8,191 MiB) |
| GPU | NVIDIA GeForce RTX 5090, 32,607 MiB memory (`nvidia-smi --query-gpu=name,memory.total`) |
| NVIDIA driver | 580.196.07, read on the workstation (`nvidia-smi`); not recorded at run time |
| CUDA | 13.0, read on the workstation (`nvidia-smi`; the highest CUDA version the driver supports); not recorded |

The core split is read from `lscpu -e` (8 cores with two logical CPUs, 12 with one) and from the kernel's CPU lists
of the two core types (performance cores: logical CPUs 0-15, efficiency cores: 16-27). The CUDA runtime the models
used is the one of the PyTorch build of the runs, `torch 2.7.0+cu128`, recorded in every environment record; read
on the workstation, this build reports CUDA 12.8 and cuDNN 9.7.1 (`torch.version.cuda`,
`torch.backends.cudnn.version()` in the main environment).

## Operating system

Ubuntu 24.04.5 LTS, read on the workstation (`/etc/os-release`); the release is not recorded per run. All
environment records name glibc 2.39, the C library version of this Ubuntu installation (`ldd --version`: Ubuntu
GLIBC 2.39). The Linux kernel (x86_64) is recorded in the platform string of each environment record; the records
name the kernels 7.0.0-34-generic, 7.0.0-38-generic and 7.0.0-42-generic.

## Software

Python 3.12.10 in all environment records.

### Library versions

All environment records carry these versions:

| package | version |
|---|---|
| torch | 2.7.0+cu128 |
| xgboost | 3.0.0 |
| lightgbm | 4.6.0 |
| catboost | 1.2.8 |
| statsmodels | 0.14.4 |
| scikit-learn | 1.6.1 |
| numpy | 2.2.4 |
| pandas | 2.2.3 |
| scipy | 1.15.2 |
| pvlib | 0.15.2 |
| optuna | 4.2.1 |
| transformers | 5.16.1 |
| chronos-forecasting | 2.3.1 |
| tirex-2 | 0.2.1 |
| xlstm | 2.0.5 |
| timestral | 1.0.0 in the Timestral environment; not installed in the main environment |

No library version changed during the runs. `xlstm` is a dependency of `tirex-2` and is not pinned in
`pyproject.toml`.

Libraries outside the 16 recorded ones (for example `pyarrow`, `matplotlib`) are not recorded per run. Every pin of
`pyproject.toml` equals the version installed in the main environment, read on the workstation, except `torch`
(pinned to 2.8.0; the runs used 2.7.0+cu128, see Compatibility note) and `timestral`, which is installed only in
the Timestral environment.

### Timestral environment

The Timestral arms ran in a second virtual environment. Read on the workstation from its `pyvenv.cfg` and the
`*.dist-info` folders of its `site-packages`:

- Python 3.12.10, created from the interpreter of the main environment (a conda environment) with
  `--system-site-packages`, the variant described in `docs/setup.md`;
- its own `site-packages` holds two distributions, `timestral` 1.0.0 and `pip` 25.0.1. Every other library,
  including torch 2.7.0+cu128 and transformers 5.16.1, comes from the main environment;
- `timestral` 1.0.0 declares `huggingface_hub>=0.23`, `numpy>=1.24`, `safetensors>=0.4` and `torch>=2.4`.

The environment records written from this environment (in the main predictions directory and in the AIFS 18 UTC
directory) carry the same versions as the main environment plus `timestral` 1.0.0.

### Runs

The environment records come from these runs:

- Main predictions directory: the cells of `grid.yaml`, `grid_timestral.yaml`, `grid_climatology_7d.yaml`,
  `grid_conference.yaml`, `grid_tuning.yaml`, `grid_lstm_capacity.yaml`, `grid_lstm_window_separator.yaml` and
  `grid_sensitivity_refit_covariates.yaml`, from the main and the Timestral environment.
- AIFS 18 UTC directory: `grid_sensitivity_aifs18.yaml`, from the main and the Timestral environment.
- Uncorrected AIFS directory: `grid_raw_aifs.yaml`, arms `xgboost`, `chronos2` and `tirex2`.
- Tuning check cells of the main study and of the LSTM capacity study: `evaluate_tuning_transfer.py --mode
  check_cells`; tuning default rows: `run_tuning_study.py --mode default_rows`.

The searches of the tuning study have no environment record of their own. Their study records name the device:
XGBoost and CatBoost on cpu, LSTM and PatchTST-style on cuda.

## Execution

One workstation. Jobs ran through the Slurm scheduler on the same machine. Slurm configuration, read on the
workstation: one node with 28 CPUs and 57,000 MB of memory (`RealMemory`); the GPU is configured as 4 shards, so up
to four jobs that each request a shard run on it at the same time.

Device per arm, counted from the `device` field of the cost records in the main predictions directory, for the
arms of this repository's grid files. The device is read off the fitted model, not taken from the config. The
LightGBM tuned arms of `grid_tuning.yaml` have no cells (no tuning record). `n_threads` is the thread cap of a
cell (`run_benchmark_grid.py --n_threads`), not an exclusive allocation of cores.

| arms | device | cells | `n_threads`: cells |
|---|---|---|---|
| `seasonal_naive_168` | cpu | 46 | 2: 46 |
| `climatology_7d` | cpu | 23 | 2: 23 |
| `ridge` | cpu | 92 | 2: 92 |
| `sarimax` | cpu | 46 | 1: 46 |
| XGBoost arms (1) | cpu | 926 | 2: 926 |
| `lightgbm` | cpu | 92 | 2: 92 |
| CatBoost arms (2) | cpu | 1,122 | 2: 1,122 |
| `lstm` | cuda | 414 | 2: 368 (276 at window 26w, 92 at 8w); 4: 46 (8w) |
| LSTM variants (3) | cuda | 690 | 4: 690 |
| `patchtst` | cuda | 276 | 2: 276 |
| `patchtst_hp_transfer` | cuda | 276 | 4: 276 |
| `tft` | cuda | 92 | 2: 92 |
| Chronos-2 arms (4) | cuda | 276 | 2: 276 |
| `chronos2_gradonly` | cuda | 46 | 4: 46 |
| Timestral arms (5) | cuda | 736 | 2: 736 |
| `timestral_209m_gradonly` | cuda | 46 | 4: 46 |
| TiRex-2 arms (6) | cpu | 230 | 2: 230 |
| total | cpu 2,577; cuda 2,852 | 5,429 | 1: 46; 2: 4,279; 4: 1,104 |

1. `xgboost`, `xgboost_level`, `xgboost_mse`, `xgboost_conference`, `xgboost_mos_d2`, `xgboost_mos_d3`,
   `xgboost_fs_local`, `xgboost_fs_transfer`, `xgboost_hp_local`, `xgboost_hp_transfer`.
2. `catboost`, `catboost_every7`, `catboost_every30`, `catboost_withtemp`, `catboost_fs_local`,
   `catboost_fs_transfer`, `catboost_hp_local`, `catboost_hp_transfer`.
3. `lstm_every7`, `lstm_every30`, `lstm_withtemp`, `lstm_hp_transfer`, `lstm_cap_transfer`.
4. `chronos2`, `chronos2_fp32`, `chronos2_nocov`, `chronos2_mos_d2`, `chronos2_mos_d3`.
5. `timestral_5m`, `timestral_28m`, `timestral_123m`, `timestral_209m`, the four `_nocov` arms of these sizes,
   `timestral_209m_ctx4096`, `timestral_209m_ctx8192`.
6. `tirex2`, `tirex2_nocov`, `tirex2_gradonly`, `tirex2_mos_d2`, `tirex2_mos_d3`.

TiRex-2 runs on the CPU by design (`model_params.device: cpu`; its cuda path builds Triton kernels, see
`docs/setup.md`). In the AIFS 18 UTC directory, `catboost` and `tirex2` ran on cpu with 2 threads and `chronos2`,
`lstm` and `timestral_209m` on cuda with 4 threads (46 cells each). In the uncorrected AIFS directory, `xgboost` and
`tirex2` ran on cpu and `chronos2` on cuda (46 cells each, 2 threads).

## Timing caveat

The times in the cost records (`fit_seconds`, `predict_seconds`) come from jobs that ran at the same time on one
node and shared its CPU cores and its GPU. They are indicative, not benchmarks. Computing cost is therefore not
compared between models.

## Compatibility note

`pyproject.toml` pins the library versions of the runs (section Library versions), except torch:

- The runs used torch 2.7.0+cu128 with `tirex-2` 0.2.1 (both versions recorded). `tirex-2` 0.2.1 declares
  `torch>=2.8.0` in its metadata, so the published install pins `torch==2.8.0`; with 2.7.0 an installer that
  enforces declared requirements refuses the install. The stored predictions and scores of the paper were
  produced with 2.7.0+cu128 and do not depend on the pin.
- The pin does not fix the CUDA variant of the torch wheel; check that the installed torch 2.8.0 build supports
  your GPU and driver.
