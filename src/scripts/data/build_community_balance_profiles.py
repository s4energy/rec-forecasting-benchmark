"""Seasonal x hourly balance profiles of consumption and feed-in per community.

Writes into --output_dir: `profile.csv` (community_id, season, Europe/Vienna hour), `summary.csv` (community_id,
season), `cross_community.csv` (season, over communities) and `provenance.json`. Reads the local community aggregates
only.

    PYTHONPATH=src python src/scripts/data/build_community_balance_profiles.py \
        --communities 1,2,3 --start_local 2025-06-04 --end_local 2026-08-31 --output_dir <dir>
"""

import argparse
import hashlib
import logging
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.communities import community_balance
from rec_forecasting_benchmark.benchmark.run import data_loading, provenance_writer
from rec_forecasting_benchmark.utils.cli_lists import joined_list

LOGGER = logging.getLogger("build_community_balance_profiles")


def parse_arguments(argv):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--communities", nargs="+", required=True, help="space or comma separated community ids")
    parser.add_argument("--start_local", required=True, help="first calendar day, Europe/Vienna, inclusive, YYYY-MM-DD")
    parser.add_argument("--end_local", required=True, help="last calendar day, Europe/Vienna, inclusive, YYYY-MM-DD")
    parser.add_argument("--communities_dir", default=None,
                        help="directory of the community files; default <data root>/communities")
    parser.add_argument("--output_dir", required=True, help="directory of the profile tables")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md")
    arguments = parser.parse_args(argv)
    arguments.communities = joined_list(arguments.communities)
    return arguments
def file_sha256(path: pathlib.Path) -> str:
    """Hex sha256 of the file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    """Builds the profiles; exit code 2 for a non-empty output dir, 3 for a community with no hour of both parts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    if arguments.data_root:
        data_loading.set_data_root(arguments.data_root)
    community_ids = [int(value) for value in arguments.communities.split(",")]
    communities_dir = pathlib.Path(arguments.communities_dir) if arguments.communities_dir else None
    out_dir = pathlib.Path(arguments.output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        LOGGER.error("refused: %s exists and is not empty", out_dir)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    profiles, summaries, inputs = [], [], {}
    for community_id in community_ids:
        path = data_loading.community_file(community_id, communities_dir)
        inputs[str(path)] = file_sha256(path)
        hourly = data_loading.load_community_hourly(community_id, communities_dir)
        window = community_balance.restrict_to_local_window(hourly, arguments.start_local, arguments.end_local)
        labelled = community_balance.label_hours(window)
        if labelled.empty:
            LOGGER.error("community %s: no hour with both parts in the window", community_id)
            return 3
        profile = community_balance.balance_profile(labelled)
        summary = community_balance.balance_summary(labelled, profile)
        profiles.append(profile.assign(community_id=community_id))
        summaries.append(summary.assign(community_id=community_id))
        LOGGER.info("community %s: %d hours with both parts", community_id, len(labelled))

    profile_table = pd.concat(profiles, ignore_index=True)
    summary_table = pd.concat(summaries, ignore_index=True)
    cross_table = community_balance.cross_community_summary(summary_table)
    profile_table[["community_id", *community_balance.PROFILE_COLUMNS]].to_csv(out_dir / "profile.csv", index=False)
    summary_table[["community_id", *community_balance.SUMMARY_COLUMNS]].to_csv(out_dir / "summary.csv", index=False)
    cross_table.to_csv(out_dir / "cross_community.csv", index=False)
    provenance_writer.write_sidecar(
        out_dir / "provenance.json", entrypoint="build_community_balance_profiles.py", communities=community_ids,
        start_local=arguments.start_local, end_local=arguments.end_local, timezone=community_balance.LOCAL_TIMEZONE,
        seasons=dict(community_balance.SEASON_BY_MONTH), net_definition="generation - consumption",
        hour_rule="hourly sum of four quarter hours, null unless all four exist (data_loading.load_community_hourly)",
        inputs_sha256=inputs, device="cpu", model_class=None, seed=None)
    print(cross_table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
