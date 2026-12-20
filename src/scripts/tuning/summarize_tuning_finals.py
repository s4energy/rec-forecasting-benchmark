"""One-row-per-unit summary of the final tuning studies of one label. Reads study records only; no model is fitted.

    cd <repo> && PYTHONPATH=src python src/scripts/tuning/summarize_tuning_finals.py --label <label>

writes `<tuning_root>/<label>/report/finals_summary.csv` and `finals_summary_provenance.json`. The objectives are
search objectives on the pre-window search origins, not test results.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.benchmark.tuning.tuning_finals_summary import NOTE, finals_summary_table

DEFAULT_TUNING_ROOT = "outputs/tuning"
DEFAULT_LABEL = "main"


def parse_arguments(argv=None):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default=DEFAULT_LABEL,
                        help="label directory of the final studies under --tuning_root")
    parser.add_argument("--tuning_root", default=DEFAULT_TUNING_ROOT, help="root of the tuning outputs")
    parser.add_argument("--output_dir", default=None, help="default <tuning_root>/<label>/report")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Summarises the study records of the label and writes the summary table and its provenance."""
    arguments = parse_arguments(argv)
    root = pathlib.Path(arguments.tuning_root) / arguments.label
    out_dir = pathlib.Path(arguments.output_dir or root / "report")
    paths = sorted((root / "studies").glob("study_*.json"))
    if not paths:
        raise FileNotFoundError(f"no study records under {root / 'studies'}")
    records = [json.loads(path.read_text()) for path in paths]
    table = finals_summary_table(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "finals_summary.csv", index=False)
    write_sidecar(out_dir / "finals_summary_provenance.json", device=sorted(set(",".join(table["devices"]).split(","))),
                  model_class=sorted({record["model_class"] for record in records}), seed=None,
                  label=arguments.label, source_dir=str(root / "studies"), n_records=len(records),
                  n_units=len(table), note=NOTE)
    shown = table[["arm", "target", "community_id", "fs_trials", "hp_trials", "default_objective", "fs_objective",
                   "hp_objective", "ratio_hp_to_default", "n_fs_features_selected", "study_wall_seconds"]]
    print(shown.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"{len(records)} records, {len(table)} units; outputs in {out_dir}\n{NOTE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
