"""Rank associations between community properties and per-community benchmark results (descriptive, Spearman).

Writes into --output_dir: `measures.csv` (community_id, target, measure, value), `associations.csv` (target, measure,
property, rho, p, Holm p) and `provenance.json`. Reads the scored breakdowns and the community table only.

    PYTHONPATH=src python src/scripts/evaluation/correlate_community_properties.py \
        --scores_dir <scores_dir> \
        --community_table_csv <community_table.csv> \
        --output_dir <dir>
"""

import argparse
import hashlib
import logging
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.communities import community_associations
from rec_forecasting_benchmark.benchmark.scoring import evaluation_io
from rec_forecasting_benchmark.benchmark.run import provenance_writer
from rec_forecasting_benchmark.utils.cli_lists import split_list

LOGGER = logging.getLogger("correlate_community_properties")
TARGETS = ["consumption", "generation"]
BEST_TRAINED_ARM = {"consumption": "catboost", "generation": "lstm"}
FOUNDATION_ARMS = ["timestral_209m", "chronos2", "tirex2"]
TRAINED_ARMS = ["ridge", "xgboost", "lightgbm", "catboost", "lstm", "patchtst", "tft"]
DEFAULT_PROPERTIES = ["reporting_meters_median", "consumption_daily_kwh_mean", "generation_daily_kwh_mean",
                      "consumption_daily_kwh_per_meter_mean", "generation_to_consumption_ratio",
                      "night_generation_share", "consumption_winter_to_summer_ratio",
                      "consumption_weekend_to_weekday_ratio", "reporting_meters_growth"]


def parse_arguments(argv):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores_dir", required=True, help="root holding consumption/ and generation/")
    parser.add_argument("--sample", default=evaluation_io.COMMON_ORIGINS_SAMPLE,
                        help="sample subdirectory below <scores_dir>/<target>/, the evaluate_benchmark.py output")
    parser.add_argument("--community_table_csv", required=True, help="community table of build_community_table.py")
    parser.add_argument("--tier", default="aifs", help="weather tier of the ratios")
    parser.add_argument("--lead_window", default="24-72h", help="lead window of the ratios (24-72h: lead hours 24-71)")
    parser.add_argument("--properties", nargs="+", default=DEFAULT_PROPERTIES,
                        help="columns of the community table correlated with the results")
    parser.add_argument("--output_dir", required=True, help="directory of the association tables")
    arguments = parser.parse_args(argv)
    arguments.properties = split_list(arguments.properties)
    return arguments
def file_sha256(path: pathlib.Path) -> str:
    """Hex sha256 of the file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    """Builds the per-community measures and their rank associations with the community properties; refuses a
    non-empty --output_dir (exit 2)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    scores_dir = pathlib.Path(arguments.scores_dir)
    out_dir = pathlib.Path(arguments.output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        LOGGER.error("refused: %s exists and is not empty", out_dir)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = {}
    measures = []
    for target in TARGETS:
        breakdown_dir = scores_dir / target / arguments.sample / "breakdown"
        roster_path = breakdown_dir / "per_community_roster.csv"
        cost_path = breakdown_dir / "per_community_weather_cost.csv"
        inputs[str(roster_path)] = file_sha256(roster_path)
        inputs[str(cost_path)] = file_sha256(cost_path)
        roster = pd.read_csv(roster_path, dtype={"lead_day": str})
        cost = pd.read_csv(cost_path, dtype={"lead_day": str})
        arms = FOUNDATION_ARMS + [BEST_TRAINED_ARM[target]]
        measures.append(community_associations.roster_measures(roster, arguments.tier, arguments.lead_window, arms))
        measures.append(community_associations.advantage_over_best_trained(
            roster, arguments.tier, arguments.lead_window, "timestral_209m", TRAINED_ARMS))
        measures.append(community_associations.weather_cost_measures(
            cost, arguments.lead_window, ["timestral_209m", BEST_TRAINED_ARM[target]]))
    measure_table = pd.concat(measures, ignore_index=True)

    table_path = pathlib.Path(arguments.community_table_csv)
    inputs[str(table_path)] = file_sha256(table_path)
    properties = pd.read_csv(table_path)
    associations = community_associations.rank_associations(measure_table, properties, arguments.properties)

    measure_table.to_csv(out_dir / "measures.csv", index=False)
    associations.to_csv(out_dir / "associations.csv", index=False)
    provenance_writer.write_sidecar(
        out_dir / "provenance.json", entrypoint="correlate_community_properties.py", tier=arguments.tier,
        lead_day=arguments.lead_window, properties=arguments.properties, best_trained_arm=BEST_TRAINED_ARM,
        trained_arms=TRAINED_ARMS, statistic="Spearman rank correlation over communities, Holm over all rows",
        inputs_sha256=inputs, device="cpu", model_class=None, seed=None)
    strongest = associations.reindex(associations.spearman_rho.abs().sort_values(ascending=False).index)
    print(strongest.head(25).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
