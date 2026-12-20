# Community identifiers

Data files and `sites.csv` identify a community by `community_code` (see `data_schema.md`).
The code additionally carries an integer `community_id`, which is used in cell identifiers,
prediction tables, grid configs (`communities: [...]`) and score files.

`community_id` is the 1-based row position of the community in `sites.csv`
(`rec_forecasting_benchmark.benchmark.run.data_loading.read_sites` inserts it as `1..n`). Consequences:

- Reordering, inserting or deleting rows of `sites.csv` changes every `community_id`. Keep `sites.csv`
  stable once cells have been written; append new communities at the end.
- Grid configs in `config/journal_benchmark/grids/` that list community ids, such as `communities: [1, 2, 3]`,
  use placeholders; they refer to the first rows of your own `sites.csv`.
- `build_weather_sites.py` writes `community_code_map.csv` (`community_id, community_code, lat, lon`), plus
  `weather_sites.csv` and `community_sites.csv`, from the same file.

## Ids in the paper's runs

In the paper's runs, `community_id` n is the community the paper calls `Cnn` (C01 to C23), i.e. row n of the
`sites.csv` of those runs. The included tuning results (`config/journal_benchmark/tuning_results/`) use these ids:
`community_id` 12 in a record is the paper's C12. The ids are matched by number only: with your own `sites.csv`, a
tuned cell of row 1, 2, 3, 8, 15 or 18 (and 12 for consumption) resolves to that tuning community's `local` or `loco`
entry, and any other row receives the transferred configuration when it is a transfer community of the tuning rule.
