"""Absolute MAE (kWh) per community and model.

    PYTHONPATH=src python src/scripts/evaluation/tabulate_absolute_errors.py \
        --scores_dir <scores_dir> \
        --output_dir <output_dir>

Reads `<scores_dir>/<target>/<sample>/breakdown/per_community_roster.csv` (the family sample of the roster and
the ratios; the control arm's MAE from its `control_mae` column) and writes per
target `absolute_mae_<target>_<tier>.csv` and `provenance.json`.
With --strata_dir (output of `stratify_errors.py` on the same sample, one subdirectory per target) it also writes
`normalised_mae_<target>_<tier>.csv`: MAE in percent of the community's mean truth over the evaluated hours, plus a
`mean_truth` column; it stops when the strata sample is not the scored sample
(`absolute_error_table.evaluation_mean_truth`).
"""

import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.benchmark.scoring import absolute_error_table, evaluation_io
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.utils.cli_lists import split_list

ARMS_BY_TARGET = {
    "consumption": ["seasonal_naive_168", "xgboost", "catboost", "lstm", "chronos2", "tirex2", "timestral_209m"],
    "generation": ["seasonal_naive_168", "xgboost", "catboost", "lstm", "chronos2", "tirex2", "timestral_209m"],
}


def main() -> None:
    """Writes the absolute (and with --strata_dir the normalised) MAE tables per target and tier."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores_dir", required=True, help="root holding consumption/ and generation/")
    parser.add_argument("--sample", default=evaluation_io.COMMON_ORIGINS_SAMPLE,
                        help="sample subdirectory below <scores_dir>/<target>/, the evaluate_benchmark.py output")
    parser.add_argument("--output_dir", required=True, help="directory of the error tables")
    parser.add_argument("--tiers", nargs="+", default=["aifs", "analysis"], help="weather tiers tabulated")
    parser.add_argument("--lead_window", default=absolute_error_table.LEAD_WINDOW_DEFAULT,
                        help="lead window of the errors (24-72h: lead hours 24-71)")
    parser.add_argument("--community_code_map_csv", default=None,
                        help="community_id to community_code map of build_weather_sites.py"
                             " (default: <data_root>/weather_downloads/community_code_map.csv,"
                             " or data/weather_downloads/community_code_map.csv without --data_root)")
    parser.add_argument("--control_arm", default="seasonal_naive_168", help="arm of the relative columns")
    parser.add_argument("--strata_dir", default=None, help="stratify_errors output root with <target>/strata_errors.csv")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; only sets the default paths of this entry point")
    arguments = parser.parse_args()
    arguments.community_code_map_csv = arguments.community_code_map_csv or str(
        pathlib.Path(arguments.data_root or "data") / "weather_downloads/community_code_map.csv")
    arguments.tiers = split_list(arguments.tiers)
    scores_dir, out_dir = pathlib.Path(arguments.scores_dir), pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    code_map = pd.read_csv(arguments.community_code_map_csv)
    inputs, outputs = [], []
    for target, arms in ARMS_BY_TARGET.items():
        source = scores_dir / target / arguments.sample / "breakdown" / "per_community_roster.csv"
        scores = absolute_error_table.family_scores(pd.read_csv(source), arguments.control_arm)
        inputs.append(str(source))
        for tier in arguments.tiers:
            wide = absolute_error_table.absolute_mae_by_community(scores, arms, tier, arguments.lead_window)
            coded = absolute_error_table.with_community_codes(wide, code_map)
            stem = f"absolute_mae_{target}_{tier}"
            coded.to_csv(out_dir / f"{stem}.csv")
            outputs.append(stem)
            if arguments.strata_dir:
                strata_source = pathlib.Path(arguments.strata_dir) / target / "strata_errors.csv"
                mean_truth = absolute_error_table.evaluation_mean_truth(pd.read_csv(strata_source), wide, tier)
                normalised = absolute_error_table.normalised_mae_percent(wide, mean_truth)
                normalised["mean_truth"] = mean_truth
                normalised_stem = f"normalised_mae_{target}_{tier}"
                absolute_error_table.with_community_codes(normalised, code_map).to_csv(out_dir / f"{normalised_stem}.csv")
                inputs.append(str(strata_source))
                outputs.append(normalised_stem)
                print(f"{normalised_stem}: nMAE % per arm, min-max over communities: "
                      + ", ".join(f"{arm} {normalised[arm].min():.1f}-{normalised[arm].max():.1f}" for arm in arms))
            print(f"{stem}: {len(coded)} communities, median MAE per arm (kWh/h): "
                  + ", ".join(f"{arm} {coded[arm].median():.1f}" for arm in arms))
    write_sidecar(out_dir / "provenance.json", argv=sys.argv[1:], inputs=inputs, outputs=outputs,
                  lead_window=arguments.lead_window, arms_by_target=ARMS_BY_TARGET, unit="kWh per hour (MAE of hourly sums)")


if __name__ == "__main__":
    main()
