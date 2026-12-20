"""Builds the descriptive table of the admitted communities (CSV and summary) with its provenance.

Reads only local parquet and CSV through `rec_forecasting_benchmark.benchmark.run.data_loading`. Refuses to write from a
dirty git tree unless `--allow_dirty` is passed.
"""

import argparse
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from rec_forecasting_benchmark.benchmark.communities import community_table  # noqa: E402
from rec_forecasting_benchmark.benchmark.run.data_loading import (  # noqa: E402
    community_file, load_community_hourly, set_data_root)

LOGGER = logging.getLogger("build_community_table")

DEFAULT_DIRECTORY = "outputs/"


def main():
    """Builds the community table and writes it with its summary and provenance."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--admitted_csv", default=DEFAULT_DIRECTORY + "admitted_communities.csv",
                        help="admission table of build_admitted_communities.py")
    parser.add_argument("--generation_strata_csv", default=DEFAULT_DIRECTORY + "generation_strata.csv",
                        help="generation stratum per community (build_admitted_communities.py)")
    parser.add_argument("--community_code_map_csv", default=None,
                        help="community_id to community_code map of build_weather_sites.py"
                             " (default: <data_root>/weather_downloads/community_code_map.csv,"
                             " or data/weather_downloads/community_code_map.csv without --data_root)")
    parser.add_argument("--describe_start", default="2025-06-04", help="first calendar day described, Europe/Vienna, "
                                                                       "inclusive")
    parser.add_argument("--describe_end", default="2026-08-28", help="last calendar day described, Europe/Vienna, "
                                                                     "inclusive")
    parser.add_argument("--long_history_min_months", type=float, default=6,
                        help="months of history before the evaluation start of the admission run "
                             "(months_before_window of --admitted_csv) that count as a long history; the default 6 "
                             "separates the paper's short- and long-history groups at the admission defaults")
    parser.add_argument("--allow_dirty", action="store_true",
                        help="allow a dirty working tree (recorded in the provenance)")
    parser.add_argument("--output_dir", required=True, help="directory of the community table")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md")
    arguments = parser.parse_args()
    if arguments.data_root:
        set_data_root(arguments.data_root)
    arguments.community_code_map_csv = arguments.community_code_map_csv or str(
        pathlib.Path(arguments.data_root or "data") / "weather_downloads/community_code_map.csv")

    communities = community_table.read_admitted_communities(
        arguments.admitted_csv, arguments.generation_strata_csv, arguments.community_code_map_csv,
        arguments.long_history_min_months)
    table = community_table.build_community_table(communities, load_community_hourly,
                                                  arguments.describe_start, arguments.describe_end)
    community_table.write_table_outputs(
        table, pathlib.Path(arguments.output_dir),
        [pathlib.Path(path)
         for path in (arguments.admitted_csv, arguments.generation_strata_csv, arguments.community_code_map_csv)]
        + [community_file(int(community_id)) for community_id in communities.community_id],
        arguments.describe_start, arguments.describe_end, allow_dirty=arguments.allow_dirty,
        site_coordinates=communities[["lat", "lon"]])
    LOGGER.info("wrote %d communities to %s", len(table), arguments.output_dir)


if __name__ == "__main__":
    main()
