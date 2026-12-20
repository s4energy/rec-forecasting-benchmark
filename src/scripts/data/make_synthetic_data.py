"""Write a synthetic input set for the benchmark: community series, sites, analysis weather, forecast tier.

The files follow `docs/data_schema.md` and contain no measured data; see
`rec_forecasting_benchmark/benchmark/run/synthetic_data.py` for what is modelled. The default period, 2024-01-01 to
2026-01-31, leaves more than a 26-week training window plus the feature lookback in front of a
15-month evaluation window (for example 2024-11-01 to 2026-01-28).

    PYTHONPATH=src python src/scripts/data/make_synthetic_data.py --output_dir data
"""

import argparse
import logging
import pathlib
import sys

from rec_forecasting_benchmark.benchmark.run import synthetic_data
from rec_forecasting_benchmark.utils.cli_lists import split_list

LOGGER = logging.getLogger("make_synthetic_data")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output_dir", type=pathlib.Path, required=True, help="data root to write")
    parser.add_argument("--n_communities", type=int, default=synthetic_data.DEFAULT_N_COMMUNITIES,
                        help="number of synthetic communities")
    parser.add_argument("--start", default=synthetic_data.DEFAULT_START, help="first calendar day, Europe/Vienna, "
                                                                              "inclusive, YYYY-MM-DD")
    parser.add_argument("--end", default=synthetic_data.DEFAULT_END, help="last calendar day, Europe/Vienna, "
                                                                          "inclusive, YYYY-MM-DD")
    parser.add_argument("--seed", type=int, default=synthetic_data.DEFAULT_SEED,
                        help="random seed; the output is deterministic in it")
    parser.add_argument("--missing_quarter_hours", type=int, default=synthetic_data.DEFAULT_MISSING_QUARTER_HOURS,
                        help="absent rows per community: one complete hour plus single quarter hours")
    parser.add_argument("--night_generation_codes", nargs="*",
                        default=list(synthetic_data.DEFAULT_NIGHT_GENERATION_CODES),
                        help="communities with a small constant night generation component")
    arguments = parser.parse_args(argv)
    arguments.night_generation_codes = split_list(arguments.night_generation_codes)
    return arguments
def main(argv: list[str] | None = None) -> int:
    """Generates the synthetic set and writes it with its manifest under `--output_dir`."""
    arguments = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    dataset = synthetic_data.generate_synthetic_dataset(
        n_communities=arguments.n_communities, start=arguments.start, end=arguments.end, seed=arguments.seed,
        missing_quarter_hours=arguments.missing_quarter_hours,
        night_generation_codes=tuple(arguments.night_generation_codes))
    manifest = synthetic_data.write_synthetic_dataset(dataset, arguments.output_dir)
    for name, record in manifest["files"].items():
        LOGGER.info("%s: %d rows", name, record["rows"])
    LOGGER.info("wrote %d files under %s", len(manifest["files"]) + 1, arguments.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
