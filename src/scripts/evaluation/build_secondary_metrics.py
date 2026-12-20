"""Secondary metrics of the roster per target from an evaluator's score files.

Reads `<scores_dir>/<target>/<sample>/scores_seed_mean.parquet` (seed-mean per community) and `scores.parquet`
(per seed) and writes into --output_dir: `secondary_metrics.csv` (AvgRelRMSE, AvgRelMAE recomputed from the seed means,
median R2, per target/model/tier/lead day), `seed_spread_per_seed.csv`, `seed_spread.csv` and `provenance.json`.
With --normalised_dir (output of `tabulate_absolute_errors.py --strata_dir`) it also writes `nmae_median.csv`: per
target, tier and model the median over communities of the MAE in percent of the community's mean level, for the lead
window of that run, and the range of the mean level.

    PYTHONPATH=src python src/scripts/evaluation/build_secondary_metrics.py \
        --scores_dir <evaluator dir> --sample common_origins --output_dir <dir>
"""

import argparse
import hashlib
import logging
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import evaluation_io, secondary_metrics
from rec_forecasting_benchmark.benchmark.run import provenance_writer
from rec_forecasting_benchmark.utils.cli_lists import split_list

LOGGER = logging.getLogger("build_secondary_metrics")
TARGETS = ("consumption", "generation")


def parse_arguments(argv):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores_dir", required=True, help="evaluator output with <target>/<sample>/ below")
    parser.add_argument("--sample", default=evaluation_io.COMMON_ORIGINS_SAMPLE,
                        help="sample subdirectory below <scores_dir>/<target>/, the evaluate_benchmark.py output")
    parser.add_argument("--control_arm", default=secondary_metrics.REFERENCE_ARM,
                        help="arm the relative metrics are taken against")
    parser.add_argument("--normalised_dir", default=None,
                        help="tabulate_absolute_errors.py output with normalised_mae_<target>_<tier>.csv")
    parser.add_argument("--lead_window", default="24-72h",
                        help="lead window of the --normalised_dir run (its --lead_window)")
    parser.add_argument("--tiers", nargs="+", default=["aifs", "analysis"], help="tiers read from --normalised_dir")
    parser.add_argument("--output_dir", required=True, help="directory of the metric tables")
    arguments = parser.parse_args(argv)
    arguments.tiers = split_list(arguments.tiers)
    return arguments
def file_sha256(path: pathlib.Path) -> str:
    """Hex sha256 of the file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    """Builds the secondary-metric and seed-spread tables (and nmae_median.csv with --normalised_dir); refuses a
    non-empty --output_dir (exit 2)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    out_dir = pathlib.Path(arguments.output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        LOGGER.error("refused: %s exists and is not empty", out_dir)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    tables, per_seed_tables, spread_tables, inputs = [], [], [], {}
    for target in TARGETS:
        directory = pathlib.Path(arguments.scores_dir) / target / arguments.sample
        seed_mean_path, per_seed_path = directory / "scores_seed_mean.parquet", directory / "scores.parquet"
        for path in (seed_mean_path, per_seed_path):
            inputs[str(path)] = file_sha256(path)
        seed_mean = pd.read_parquet(seed_mean_path)
        rmse = secondary_metrics.geometric_mean_relative(seed_mean, "rmse", arguments.control_arm)
        mae = secondary_metrics.geometric_mean_relative(seed_mean, "mae", arguments.control_arm)
        r2 = secondary_metrics.median_over_communities(seed_mean, "r2")
        table = (rmse.merge(mae.drop(columns="n_communities"), on=secondary_metrics.GROUP_KEYS)
                 .merge(r2, on=secondary_metrics.GROUP_KEYS, how="left"))
        tables.append(table)
        per_seed, spread = secondary_metrics.seed_spread(pd.read_parquet(per_seed_path), "mae", arguments.control_arm)
        per_seed_tables.append(per_seed)
        spread_tables.append(spread)
        LOGGER.info("%s: %d model cells, %d multi-seed cells", target, len(table), len(spread))

    if arguments.normalised_dir is not None:
        medians = []
        for target in TARGETS:
            for tier in arguments.tiers:
                path = pathlib.Path(arguments.normalised_dir) / f"normalised_mae_{target}_{tier}.csv"
                inputs[str(path)] = file_sha256(path)
                medians.append(secondary_metrics.median_normalised_mae(pd.read_csv(path), target, tier,
                                                                       arguments.lead_window))
        pd.concat(medians, ignore_index=True).to_csv(out_dir / "nmae_median.csv", index=False)

    pd.concat(tables, ignore_index=True).to_csv(out_dir / "secondary_metrics.csv", index=False)
    pd.concat(per_seed_tables, ignore_index=True).to_csv(out_dir / "seed_spread_per_seed.csv", index=False)
    spread = pd.concat(spread_tables, ignore_index=True)
    spread.to_csv(out_dir / "seed_spread.csv", index=False)
    provenance_writer.write_sidecar(
        out_dir / "provenance.json", entrypoint="build_secondary_metrics.py", scores_dir=arguments.scores_dir,
        sample=arguments.sample, reference_arm=arguments.control_arm, normalised_dir=arguments.normalised_dir,
        definition="geometric mean over communities of metric(model)/metric(reference), same target, tier, window, "
                   "normalisation and lead day; R2 median over communities of the per-community pooled R2",
        inputs_sha256=inputs, device=None, model_class=None, seed=None)
    print(spread[spread.lead_day == "24-72h"].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
