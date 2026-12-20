# Data root

This directory is the default data root of the README and the docs (`--data_root data`). It ships empty: only this
file and the `.gitkeep` placeholders are tracked, everything else in it is ignored by git. The column definitions,
dtypes, units and time conventions are in [`docs/data_schema.md`](../docs/data_schema.md); the community ids in
[`docs/id_mapping.md`](../docs/id_mapping.md); terms in [`docs/glossary.md`](../docs/glossary.md).

```
data/
  communities/community_<code>.parquet       one file per community: time, consumption_kwh, generation_kwh,
                                             metering_points (quarter-hourly, UTC)
  sites.csv                                  community_code, latitude, longitude (one row per community)
  inca/inca_<lat>_<lon>.parquet              analysis weather per coordinate: time, grad, temp, lat, lon (hourly)
  aifs_tier/<tier>_tier_<lat>_<lon>.parquet  forecast weather per coordinate: time, issue_time, run_time,
                                             lead_hours, temp, grad
  aifs_tier_raw/aifs_tier_<lat>_<lon>.parquet  uncorrected forecast weather, same columns (forecast-weather experiments)
  night_producing_generation_share.csv       community_id, night_producing_generation_share
                                             (input of the generation stratum, docs/data_schema.md)
  weather_downloads/                         inputs and downloads of the weather entry points (below)
```

`communities/`, `sites.csv`, `inca/` and `aifs_tier/` are read by the benchmark loaders. `<lat>` and `<lon>` have
four decimals. The night-producing share is read by `build_admitted_communities.py` from its default path
`data/night_producing_generation_share.csv` (option `--night_producing_share_csv`).

`weather_downloads/` is the default location of the weather entry points: the site tables of
`build_weather_sites.py`, `raw/<product>/` (NWP downloads) and `tawes/` (station series). The download and tier
commands are in [`docs/data_schema.md`](../docs/data_schema.md), section Weather downloads; the order of all steps
is in [`docs/reproduce_paper.md`](../docs/reproduce_paper.md).

The Quickstart writes a synthetic set in this layout with `make_synthetic_data.py --output_dir data`, plus
`synthetic_manifest.json`. Remove the synthetic files before you place your own data here.
