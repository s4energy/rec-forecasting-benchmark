# Input data schema

The repository contains no measured energy or weather data. The short-term forecasting benchmark reads the files
below; `src/scripts/data/make_synthetic_data.py` writes a synthetic set in exactly this layout, and
`tests/run/synthetic_data_test.py` reads such a set through the loaders, so the input path can be checked without
access to any real data.

The README and the Quickstart use `data/` as the data root; its directory tree is in
[`data/README.md`](../data/README.md). Terms such as tier, origin and issue time are defined in
[`glossary.md`](glossary.md).

`<lat>` and `<lon>` are written with four decimals (`f"{lat:.4f}"`), e.g. `inca_0.0000_1.0000.parquet`.
Several communities may share one coordinate and then share its weather files.

## Time conventions

- Every stored timestamp is UTC (`datetime64[ns, UTC]`).
- Forecast origins, issue times, calendar features and window bounds are defined in local time,
  `Europe/Vienna`. The synthetic set starts at local midnight of `--start` and ends with the last
  interval of the local day `--end`.

## Communities: `communities/community_<code>.parquet`

Codes are `S01`, `S02`, … One row per quarter hour; the timestamp labels the start of the interval.

| column | dtype | unit | meaning |
|---|---|---|---|
| `time` | `datetime64[ns, UTC]` | | start of the quarter hour |
| `consumption_kwh` | `float64` | kWh | energy the members drew from the grid / the community in the interval, after their own behind-the-meter generation |
| `generation_kwh` | `float64` | kWh | energy the members fed in (surplus after their own use) |
| `metering_points` | `int64` | count | metering points reporting in the interval |

A missing quarter hour is an **absent row**, not a row of nulls. Hourly targets are the sum of the
four quarter hours of the hour and are null unless all four exist (`sum(min_count=4)`); the hourly
meter count is the mean over the quarter hours that exist. The hourly series is reindexed to a
gap-free UTC hour grid, so an hour without any row becomes a null hour. The modelling frame renames the hourly
targets to `total_consumption` and `total_production` (`data_loading.TARGET_COLUMNS`); the arm configs and the
feature names (for example `total_production_lag_48h`) use these names, and "production" there means the
generation (feed-in) target.

## Sites: `sites.csv`

| column | dtype | meaning |
|---|---|---|
| `community_code` | string | `S01`, … |
| `latitude` | float | weather coordinate, decimal degrees |
| `longitude` | float | weather coordinate, decimal degrees |

The coordinate selects the weather files. The synthetic set uses placeholder coordinates
(`0.0, 0.0`, `0.0, 1.0`, …) that point at no real location.

## Analysis weather: `inca/inca_<lat>_<lon>.parquet`

Hourly, gap-free in the synthetic set. Values are the state at `time` (not an average over the hour).

| column | dtype | unit | meaning |
|---|---|---|---|
| `time` | `datetime64[ns, UTC]` | | valid time |
| `grad` | `float64` | W/m² | global horizontal irradiance |
| `temp` | `float64` | °C | 2 m air temperature |
| `lat` | `float64` | deg | coordinate of the series (constant per file) |
| `lon` | `float64` | deg | coordinate of the series (constant per file) |

Further columns may be present; a run reads only the columns its grid lists in `weather_columns`.
Lead day 1 of every forecast uses this analysis weather, and so does the training history, except for
arms with `training_weather: {source: forecast_tier, …}` (the `*_mos_d2`/`*_mos_d3` arms of `grid.yaml`),
whose history weather comes from the forecast tier.

## Forecast weather tier: `aifs_tier/<tier>_tier_<lat>_<lon>.parquet`

Long format, one block of rows per issue, sorted by `issue_time` then `time`. The default tier name
is `aifs`.

| column | dtype | unit | meaning |
|---|---|---|---|
| `time` | `datetime64[ns, UTC]` | | valid time |
| `issue_time` | `datetime64[ns, UTC]` | | when the forecast is used: 03:00 local on issue day D0 |
| `run_time` | `datetime64[ns, UTC]` | | initialisation of the weather model run behind the issue |
| `lead_hours` | `float64` | h | `time - run_time` in hours |
| `temp` | `float64` | °C | forecast 2 m air temperature |
| `grad` | `float64` | W/m² | forecast global horizontal irradiance |

Each issue is the 12:00 UTC run of the UTC day before D0 with 50 hourly leads, 10 h to 59 h, i.e.
valid times from 22:00 UTC on D0−1 to 23:00 UTC on D0+1. This covers the local days D0 and D0+1
completely, which are lead days 2 and 3 of the forecast whose origin is local midnight of D0−1
(horizon hours 24–71). An issue that does not cover all of these hours with finite `temp` and
`grad` is a gap day and its origin is dropped from every arm and tier.

The loader turns a tier file into `{issue_time: frame indexed by time}`.

## Night-producing generation share: `night_producing_generation_share.csv`

`build_admitted_communities.py` classifies each community's generation as `pv` or `mixed` (the generation stratum). The per-metering-point
step of that rule is not part of this repository: a generating metering point counts as night-producing if more than
5 % of its generation falls in local hours 23:00-03:00. Its result enters as one number per community:

| column | meaning |
|---|---|
| `community_id` | community id, as in `sites.csv` (`docs/id_mapping.md`); one row per community |
| `night_producing_generation_share` | share in [0, 1] of the community's generation supplied by its night-producing metering points |

`build_admitted_communities.py` reads the table with `--night_producing_share_csv`. Its default path is
`<data_root>/night_producing_generation_share.csv` (`data/night_producing_generation_share.csv` without `--data_root`);
with real data the file is produced
outside this repository. The synthetic set writes it: the share of the night component in the generation of the
communities listed in `--night_generation_codes` (default `S03`), and 0 for the others.

Rule applied (`MIXED_NIGHT_PRODUCING_SHARE_THRESHOLD`): `mixed` if the share is at least 0.05, else `pv`. A
community without a row gets no stratum; an admitted community without a row is an error. Outputs:
`generation_stratum` and `night_producing_generation_share` in `admitted_communities.csv`, and
`outputs/generation_strata.csv` (`community_id, night_producing_generation_share, generation_stratum`), which the
evaluation, table and figure entry points read as `--generation_strata_csv`.

## Prediction tables

A benchmark run writes one table per cell, `<predictions_root>/<grid_hash>/<cell_id>.parquet`, where
`<predictions_root>` is the grid's `predictions_root` or `run_benchmark_grid.py --predictions_dir`. One row per
origin and lead hour, columns `PREDICTION_COLUMNS` of `src/rec_forecasting_benchmark/benchmark/run/persistence.py`:

| column | dtype | meaning |
|---|---|---|
| `origin` | `datetime64[ns, UTC]` | forecast origin (local midnight Europe/Vienna, stored in UTC) |
| `time` | `datetime64[ns, UTC]` | valid hour of the prediction |
| `lead_hour` | `int16` | hours after the origin, 0 to 71 |
| `arm`, `tier`, `window`, `normalisation`, `seed` | `string`, `int16` (seed) | the cell (`glossary.md`) |
| `community_id`, `target` | `int32`, `string` | the cell's community and target |
| `prediction`, `truth` | `float64` | predicted and observed hourly kWh; `prediction` is NaN for a failed origin |
| `failed` | `bool` | the origin failed after one retry; its rows are removed from every contrast |
| `device` | `string` | device read off the fitted model (`cpu`, `cuda`) |
| `model_class` | `string` | class of the fitted model; `failed` for a failed origin |
| `retried` | `bool` | the origin needed the retry |

A table whose stored spec hash differs from the cell's current one is moved to `<predictions_root>/quarantine/`, never
overwritten. Scoring skips every cell whose path lies under a `quarantine/` directory
(`evaluation_io.QUARANTINE_DIR`), and `score_benchmark.py` refuses the quarantine as predictions directory.

## Weather downloads

The weather entry points read and write under `<data_root>/weather_downloads/` by default (`fetch_inca_reference.py`
writes `<data_root>/inca/`, `build_aifs_forecast_tier.py` `<data_root>/aifs_tier/`); without `--data_root` the
defaults are `data/weather_downloads/` and `data/` relative to the working directory. Every default can be overridden
by the entry point's flags. Some also read the
data root (`--data_root`, else `BENCHMARK_DATA_ROOT`): `download_weather_study_nwp.py`, `fetch_tawes_reference.py`
and `determine_inca_gl_convention.py` read the sites from `<data_root>/sites.csv`, `build_aifs_forecast_tier.py`
reads the analysis weather `<data_root>/inca/` for the diurnal shape and the bias correction,
`determine_inca_gl_convention.py` reads `<data_root>/inca/`, and `compare_forecast_weather_products.py` reads
`<data_root>/inca/`, `<data_root>/aifs_tier/` and `<data_root>/aifs_tier_raw/` (flags `--inca_dir`, `--tier_dir`,
`--tier_raw_dir` override them).

Run `build_weather_sites.py` first, from the repository root: it writes the site tables the other weather entry
points read.

- `weather_sites.csv`, `community_sites.csv`, `community_code_map.csv`: written by
  `build_weather_sites.py` (default `--output_dir data/weather_downloads`) from `sites.csv`;
- `raw/<product>/`: NWP runs sampled at the sites (`download_weather_study_nwp.py`,
  `download_nwp_provider_archives.py`), with provenance sidecars;
- `tawes/`: station series of the national measurement network TAWES near the sites (`fetch_tawes_reference.py`),
  read by the INCA radiation convention check (below).

The INCA analysis at the weather sites is fetched by `fetch_inca_reference.py` into `data/inca/` by default, the
analysis weather of the data root `data/`: same file names (`inca_<lat>_<lon>.parquet`) and columns (`time` in UTC,
`grad`, `temp`) as the loaders read. The default span is short; the paper's archive spans 2023-11-01 to 2026-09-01:

```bash
PYTHONPATH=src python src/scripts/weather/fetch_inca_reference.py --start 2023-11-01 --end 2026-09-01
```

The download has a time budget, `--max_seconds` (default 1800 s). It is checked before each site: once it is used
up, the run finishes the site in progress, writes its provenance file, prints "time budget reached, call again to
continue" and exits with code 2. Sites whose file already covers the span are skipped on the next call, so rerun
the same command until it exits with 0, or pass a larger `--max_seconds` for the full span in one call.

The downloader also writes `fetch_provenance.json`, `api_metadata.json` and, with `--end latest`, `pinned_end.txt`
into its output directory; the loaders ignore them.

`build_aifs_forecast_tier.py` reads `raw/aifs/` and writes the forecast tier to `data/aifs_tier/` by default. The
tier needs steps 6 to 60 of the 12 UTC runs, so the archive is downloaded with
`download_nwp_provider_archives.py --product aifs --cycle 12 --max_lead 60 --start 2024-12-01 --end 2026-09-01`
(the downloader defaults to cycle 00, 48 h and an end of 2026-06-01, before the last default issue day of the tier
builder). The downloader's `--max_seconds` budget (default 1800 s) works like the INCA one: it is checked before
each batch of run days, the run exits with code 2 when it is used up, and a rerun skips the days already on disk.

Two further tiers are read by paper grids:

- `aifs_tier_raw/` (read by `grid_raw_aifs.yaml` and `compare_forecast_weather_products.py --tier_raw_dir`): the
  uncorrected tier, `build_aifs_forecast_tier.py --raw_output --output_dir data/aifs_tier_raw`. Its file names equal
  those of the main tier, so without `--output_dir` it would overwrite `data/aifs_tier/`.
- `aifs_tier/aifs18_tier_<lat>_<lon>.parquet` (read by `grid_sensitivity_aifs18.yaml`): the 18 UTC tier, from
  `download_weather_study_nwp.py --product aifs_single --cycles 18 --start <first run day> --end <day after the last>`
  and then `build_aifs_forecast_tier.py --archive_format weather_study --run_cycle_hour_utc 18 --tier_name aifs18
  --raw_dir data/weather_downloads/raw/aifs_single`.

`compare_forecast_weather_products.py` reads the analysis weather and the tiers under the data root (above), one
INCA source for the bias correction and the scoring; `compare_aifs_cycles.py` reads
`<data_root>/inca/` and the AIFS archives `raw/aifs/` and `raw/aifs_single/` under `<data_root>/weather_downloads/` by
default (`data/` without `--data_root`).

### INCA radiation convention

`determine_inca_gl_convention.py` checks whether INCA global radiation is the value at the stated hour or the mean over
the preceding hour, against TAWES stations within 5 km of a site. The coordinates of the paper's sites are not
published, so the check runs on the sites of your `sites.csv`:

```bash
PYTHONPATH=src python src/scripts/weather/fetch_tawes_reference.py --data_root data \
    --start 2024-12-01 --end 2026-10-01
PYTHONPATH=src python src/scripts/weather/determine_inca_gl_convention.py --data_root data \
    --start 2024-12-01 --end 2026-10-01
```

`fetch_tawes_reference.py` writes the 10-minute and hourly station series, the station candidates per site and the
site-to-station map into `data/weather_downloads/tawes/`. `determine_inca_gl_convention.py` reads them and the INCA
files of `data/inca/` and writes `inca_gl_convention_sites.csv` (per site: the clear-sky centroid shift of INCA and
of the station, and the correlation and RMSE of each hourly window of the station against INCA) and
`inca_gl_convention.json` (the verdict) into `outputs/inca_radiation_convention/`. The check uses the hours that
both INCA and the station cover; the INCA command above ends on 2026-09-01, so fetch INCA with `--end 2026-10-01`
for the full window of the check.

## Synthetic data

```bash
PYTHONPATH=src python src/scripts/data/make_synthetic_data.py --output_dir data \
    --n_communities 3 --start 2024-01-01 --end 2026-01-31 --seed 1
```

The output is deterministic in `--seed`; the community with code `S<kk>` does not change when `--n_communities`
changes. The default period leaves a 26-week training window plus feature lookback in front of a
15-month evaluation window. The README Quickstart runs the pipeline on this set with
`config/quickstart/grid_quickstart.yaml`. What is modelled (daily and weekly load profiles, seasonal level,
temperature dependence, a clear-sky × clearness PV curve, members joining, one community with a
small night generation component, absent quarter hours, a forecast error that grows with lead
time) is described in `src/rec_forecasting_benchmark/benchmark/run/synthetic_data.py`. All parameters are hand-chosen;
the synthetic series resemble no real community and results on them say nothing about forecast
skill on real data.
