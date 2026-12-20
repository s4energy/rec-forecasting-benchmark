"""Count the origins whose analysis-weather input before the issue time was gap-filled with later observations.

    PYTHONPATH=src python src/scripts/weather/find_post_issue_fill_origins.py \
        --communities 1,2,3 \
        --output_dir <output_dir>

Writes `post_issue_fill_origins.csv` (one row per affected community and origin, with the changed hours),
`exclude_origins.csv` (community_id, origin; input of `evaluate_benchmark.py --exclude_origins_csv`)
and `provenance.json`.
Reads the local INCA archive only.
"""

import argparse
import logging
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.benchmark.run import data_loading, post_issue_weather_fill
from rec_forecasting_benchmark.benchmark.scoring import evaluation_io
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.utils.cli_lists import joined_list


def main() -> None:
    """Checks every origin of every community and writes the affected (community, origin) pairs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--communities", nargs="+", required=True, help="space or comma separated community ids")
    parser.add_argument("--output_dir", required=True, help="directory of the output tables")
    parser.add_argument("--first_origin", default="2025-06-04", help="first origin day checked (local date), inclusive")
    parser.add_argument("--last_origin", default="2026-08-28", help="last origin day checked (local date), inclusive")
    parser.add_argument("--context_hours", type=int, default=2048,
                        help="hours of input window before the origin that are compared")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md; overrides BENCHMARK_DATA_ROOT")
    arguments = parser.parse_args()
    arguments.communities = joined_list(arguments.communities)
    if arguments.data_root:
        data_loading.set_data_root(arguments.data_root)
    logging.basicConfig(level=logging.WARNING)

    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    origins = pd.date_range(arguments.first_origin, arguments.last_origin, freq="D").tz_localize("Europe/Vienna")
    communities = evaluation_io.parse_communities(arguments.communities)
    found = []
    for community_id in communities:
        raw = data_loading.load_analysis_weather(community_id, repair=False)
        lat, lon = data_loading.load_site_coordinate(community_id)
        rows = post_issue_weather_fill.origins_with_post_issue_fill(raw, lat, lon, origins,
                                                                    context_hours=arguments.context_hours)
        rows.insert(0, "community_id", community_id)
        found.append(rows)
        print(f"community {community_id}: {len(rows)} origins affected "
              + ", ".join(f"{o.date()} ({n} h)" for o, n in zip(rows.origin, rows.n_hours_changed)), flush=True)
    table = pd.concat(found, ignore_index=True)
    for column in ("origin", "issue", "first_changed", "last_changed"):
        table[column] = pd.to_datetime(table[column], utc=True)
    table.to_csv(out_dir / "post_issue_fill_origins.csv", index=False)
    table[["community_id", "origin"]].to_csv(out_dir / "exclude_origins.csv", index=False)
    print(f"total: {len(table)} (community, origin) pairs in {table.community_id.nunique()} of {len(communities)} communities; "
          f"{len(origins)} origins checked per community")
    write_sidecar(out_dir / "provenance.json", argv=sys.argv[1:], communities=communities,
                  first_origin=arguments.first_origin, last_origin=arguments.last_origin,
                  context_hours=arguments.context_hours, n_pairs=int(len(table)))


if __name__ == "__main__":
    main()
