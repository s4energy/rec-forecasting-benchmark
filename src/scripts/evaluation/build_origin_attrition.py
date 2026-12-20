"""Origin attrition per exclusion rule of the reference cells (xgboost, 26w, raw, seed 1; tiers analysis and aifs).

    PYTHONPATH=src python src/scripts/evaluation/build_origin_attrition.py \
        --predictions_dir outputs/predictions/<grid_hash> --output_dir <output_dir> \
        [--expected_communities 23 --expected_candidates 547]

Reads the JSON sidecar (stored skip record) and the Parquet `origin` column of every matching cell.
Writes `origin_attrition.csv` (one row per community_id, target, tier, period), `origin_attrition_summary.csv`
and `evaluation_provenance.json`. Origins are compared as Europe/Vienna local dates.

`--expected_communities` and `--expected_candidates` turn on two checks of the run: the number of cells per target and
tier, and the number of candidate origins (scored plus skipped) per cell. The paper's run has 23 and 547.
"""

import argparse
import json
import pathlib
import re
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.communities import origin_attrition
from rec_forecasting_benchmark.benchmark.run import provenance_writer
from rec_forecasting_benchmark.benchmark.scoring import scoring_io

TIERS = ("analysis", "aifs")
TARGETS = ("consumption", "generation")


def find_cells(predictions_dir: pathlib.Path, arm: str, window: str, normalisation: str, seed: int):
    """(community_id, target, tier, stem) of every cell with the exact stem
    community<id>_<target>_<arm>_<tier>_<window>_<norm>_seed<n>."""
    pattern = re.compile(rf"community(\d+)_({'|'.join(TARGETS)})_{re.escape(arm)}_({'|'.join(TIERS)})_"
                         rf"{re.escape(window)}_{re.escape(normalisation)}_seed{seed}")
    cells = []
    for path in sorted(predictions_dir.glob("*.json")):
        match = pattern.fullmatch(path.stem)
        if match:
            cells.append((int(match.group(1)), match.group(2), match.group(3), path.stem))
    return cells


def main(argv: list[str] | None = None) -> int:
    """Counts the origin attrition of the reference cells and writes the tables; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions_dir", required=True,
                        help="grid-hash directory of the cells, or the predictions root when it holds exactly one")
    parser.add_argument("--output_dir", required=True, help="directory of the output tables")
    parser.add_argument("--primary_start", default=str(origin_attrition.DEFAULT_PRIMARY_START),
                        help="first origin day (local date, inclusive) of the `primary` period")
    parser.add_argument("--arm", default="xgboost", help="arm of the reference cells")
    parser.add_argument("--roster_window", default="26w", help="training window of the reference cells")
    parser.add_argument("--normalisation", default="raw", help="normalisation of the reference cells")
    parser.add_argument("--seed", type=int, default=1, help="seed of the reference cells")
    parser.add_argument("--expected_communities", type=int, default=None,
                        help="if given, the number of cells every target and tier must have")
    parser.add_argument("--expected_candidates", type=int, default=None,
                        help="if given, the number of candidate origins (scored plus skipped) every cell must have")
    arguments = parser.parse_args(argv)
    predictions_dir = scoring_io.resolve_predictions_dir(arguments.predictions_dir)
    primary_start = pd.Timestamp(arguments.primary_start).date()

    cells = find_cells(predictions_dir, arguments.arm, arguments.roster_window, arguments.normalisation,
                       arguments.seed)
    for target in TARGETS:
        for tier in TIERS:
            found = sum(1 for _, cell_target, cell_tier, _ in cells if (cell_target, cell_tier) == (target, tier))
            if arguments.expected_communities is not None and found != arguments.expected_communities:
                raise SystemExit(f"{target}/{tier}: {found} cells, expected {arguments.expected_communities}")
    rows = []
    for community_id, target, tier, stem in cells:
        sidecar = json.loads((predictions_dir / f"{stem}.json").read_text())
        origins = pd.read_parquet(predictions_dir / f"{stem}.parquet", columns=["origin"])["origin"]
        cell_rows = origin_attrition.attrition_of_cell(sidecar, origins, primary_start)
        whole = cell_rows[0]
        if arguments.expected_candidates is not None and whole["n_candidate"] != arguments.expected_candidates:
            raise SystemExit(f"{stem}: scored + skipped = {whole['n_candidate']}, not {arguments.expected_candidates}")
        rows.extend(dict(community_id=community_id, target=target, tier=tier, **row) for row in cell_rows)
    table = pd.DataFrame(rows)
    table = table[["community_id", "target", "tier", "period", "n_candidate", "n_scored",
                   *origin_attrition.REASON_COLUMNS]]
    table = table.sort_values(["target", "tier", "period", "community_id"]).reset_index(drop=True)
    summary = origin_attrition.summarise(table)
    summary = summary[(summary["row"].isin([origin_attrition.ROW_CANDIDATE, origin_attrition.ROW_SCORED]))
                      | (summary["total"] > 0)]

    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "origin_attrition.csv", index=False)
    summary.to_csv(out_dir / "origin_attrition_summary.csv", index=False)
    provenance_writer.write_sidecar(out_dir / "evaluation_provenance.json", argv=sys.argv,
                                    predictions_dir=str(predictions_dir), primary_start=str(primary_start),
                                    cell_stems=[stem for *_, stem in cells])
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
