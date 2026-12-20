"""Count null target hours and outage hours inside the training windows of every benchmark origin.

    PYTHONPATH=src python src/scripts/benchmark/count_training_null_hours.py --output_dir <dir> \
        [--communities 1] [--targets generation] [--windows 26w,13w,8w,6w]

Reads the community series of the data root and the grid spec. Writes `null_hours_per_origin.parquet`,
`summary_per_target_window.csv`, `summary_per_community_target_window.csv`, `largest_null_pair_per_target.csv` and
`provenance.json` (commit, dirty flag, input shas).
"""

import argparse
import hashlib
import logging
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.run import data_loading, grid, provenance_writer, training_null_hours
from rec_forecasting_benchmark.utils.cli_lists import joined_list

GRID_YAML = "config/journal_benchmark/grids/grid.yaml"


def sha256_of(path: pathlib.Path) -> str:
    """Hex sha256 of the file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Counts the null and outage hours per origin and writes the count tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output_dir", required=True, help="directory of the count tables")
    parser.add_argument("--grid", default=GRID_YAML,
                        help="grid YAML whose training windows and evaluation window are counted")
    parser.add_argument("--communities", nargs="+", default=None,
                        help="space or comma separated community ids; default every admitted community")
    parser.add_argument("--targets", nargs="+", default=",".join(training_null_hours.TARGETS),
                        help="space or comma separated targets")
    parser.add_argument("--windows", nargs="+", default=",".join(training_null_hours.DEFAULT_WINDOWS),
                        help="space or comma separated training windows")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md")
    arguments = parser.parse_args(argv)
    arguments.communities = joined_list(arguments.communities)
    arguments.targets = joined_list(arguments.targets)
    arguments.windows = joined_list(arguments.windows)
    if arguments.data_root:
        data_loading.set_data_root(arguments.data_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    spec = grid.load_grid_spec(arguments.grid)
    spec = dict(spec, targets=arguments.targets.split(","))
    communities = grid.resolve_communities(
        spec, [int(community) for community in arguments.communities.split(",")] if arguments.communities else None)
    windows = arguments.windows.split(",")
    origins = training_null_hours.grid_origins(spec)

    frames, input_sha256 = [], {}
    for community_id in sorted({community for members in communities.values() for community in members}):
        hourly = data_loading.load_community_hourly(community_id)
        path = data_loading.community_file(community_id)
        input_sha256[str(path)] = sha256_of(path)
        for target in spec["targets"]:
            if community_id in communities[target]:
                frames.append(training_null_hours.count_for_pair(hourly, community_id, target, origins, windows,
                                                                 spec["outage"]))
    per_origin = pd.concat(frames, ignore_index=True)
    per_community = training_null_hours.summarise(per_origin, ["community_id", "target", "window"])
    per_target = training_null_hours.summarise(per_origin, training_null_hours.SUMMARY_KEYS)
    largest = training_null_hours.largest_null_pair_per_target(per_community)

    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_origin.to_parquet(out_dir / "null_hours_per_origin.parquet", index=False)
    per_target.to_csv(out_dir / "summary_per_target_window.csv", index=False)
    per_community.to_csv(out_dir / "summary_per_community_target_window.csv", index=False)
    largest.to_csv(out_dir / "largest_null_pair_per_target.csv", index=False)
    for name in (arguments.grid, spec["admitted_communities_csv"]):
        if pathlib.Path(name).exists():
            input_sha256[str(name)] = sha256_of(pathlib.Path(name))
    provenance_writer.write_sidecar(out_dir / "provenance.json", argv=sys.argv,
                                    communities=sorted(per_community.community_id.unique().tolist()),
                                    targets=spec["targets"],
                                    windows=windows, n_origins_per_pair=len(origins),
                                    evaluation_window=spec["evaluation_window"], input_sha256=input_sha256)
    print(per_target.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(largest.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
