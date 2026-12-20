"""Headline results with and without selected communities, plus the lead-day-1 roster (descriptive, no re-scoring).

Writes into --output_dir: `roster.csv` and `weather_cost.csv` (geometric mean of the per-community ratios over all
communities and without the excluded ones), `foundation_vs_best_trained.csv` (communities in which a foundation model
beats the lowest trained MAE), `lead_day_one.csv` (scored roster for lead day 1, both tiers) and `provenance.json`.
Fails if the re-aggregation over all communities does not reproduce the scored `roster_by_tier_and_lead.csv`.

    PYTHONPATH=src python src/scripts/evaluation/exclude_communities_sensitivity.py \
        --scores_dir <scores_dir> \
        --community_code_map_csv data/weather_downloads/community_code_map.csv \
        --exclude S01 S02 --output_dir <dir>
"""

import argparse
import hashlib
import logging
import pathlib
import sys

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.communities import community_exclusion
from rec_forecasting_benchmark.benchmark.scoring import evaluation_io
from rec_forecasting_benchmark.benchmark.run import provenance_writer
from rec_forecasting_benchmark.utils.cli_lists import split_list

LOGGER = logging.getLogger("exclude_communities_sensitivity")
TARGETS = ["consumption", "generation"]
FOUNDATION_ARMS = ["timestral_209m", "chronos2", "tirex2"]
TRAINED_ARMS = ["ridge", "sarimax", "xgboost", "lightgbm", "catboost", "lstm", "patchtst", "tft"]


def parse_arguments(argv):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores_dir", required=True, help="root holding consumption/ and generation/")
    parser.add_argument("--sample", default=evaluation_io.COMMON_ORIGINS_SAMPLE,
                        help="sample subdirectory below <scores_dir>/<target>/, the evaluate_benchmark.py output")
    parser.add_argument("--community_code_map_csv", required=True,
                        help="community_id to community_code map of build_weather_sites.py")
    parser.add_argument("--exclude", nargs="+", required=True, help="community codes, e.g. S01 S02")
    parser.add_argument("--tier", default="aifs", help="weather tier of the ratios")
    parser.add_argument("--lead_window", default="24-72h", help="lead window of the ratios (24-72h: lead hours 24-71)")
    parser.add_argument("--output_dir", required=True, help="directory of the sensitivity tables")
    arguments = parser.parse_args(argv)
    arguments.exclude = split_list(arguments.exclude)
    return arguments
def file_sha256(path: pathlib.Path) -> str:
    """Hex sha256 of the file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    """Writes the tables with and without the excluded communities; exit 2 on a non-empty --output_dir or an unknown
    community code, exit 3 when the re-aggregation over all communities does not reproduce the scored roster."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    scores_dir = pathlib.Path(arguments.scores_dir)
    out_dir = pathlib.Path(arguments.output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        LOGGER.error("refused: %s exists and is not empty", out_dir)
        return 2
    code_map_path = pathlib.Path(arguments.community_code_map_csv)
    code_map = pd.read_csv(code_map_path)
    unknown = sorted(set(arguments.exclude) - set(code_map.community_code))
    if unknown:
        LOGGER.error("unknown community codes %s", unknown)
        return 2
    excluded_community_ids = code_map[code_map.community_code.isin(arguments.exclude)].community_id.tolist()
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = {str(code_map_path): file_sha256(code_map_path)}
    roster_tables, cost_tables, advantage_tables, lead_day_one = [], [], [], []
    for target in TARGETS:
        breakdown_dir = scores_dir / target / arguments.sample / "breakdown"
        paths = {name: breakdown_dir / f"{name}.csv"
                 for name in ["per_community_roster", "per_community_weather_cost", "roster_by_tier_and_lead"]}
        for path in paths.values():
            inputs[str(path)] = file_sha256(path)
        roster = pd.read_csv(paths["per_community_roster"], dtype={"lead_day": str})
        cost = pd.read_csv(paths["per_community_weather_cost"], dtype={"lead_day": str})
        scored = pd.read_csv(paths["roster_by_tier_and_lead"], dtype={"lead_day": str})

        all_communities = community_exclusion.roster_geomean_without(roster, arguments.tier, arguments.lead_window, [])
        reference = scored[(scored.tier == arguments.tier) & (scored.lead_day == arguments.lead_window)]
        check = all_communities.merge(reference[["arm", "geomean_ratio"]], on="arm", suffixes=("", "_scored"))
        if len(check) != len(all_communities) or not np.allclose(check.geomean_ratio, check.geomean_ratio_scored, rtol=1e-9):
            LOGGER.error("re-aggregation does not reproduce roster_by_tier_and_lead.csv for %s", target)
            return 3
        without = community_exclusion.roster_geomean_without(roster, arguments.tier, arguments.lead_window,
                                                             excluded_community_ids)
        roster_tables.append(all_communities.merge(without, on=["target", "arm"], suffixes=("_all", "_without")))
        cost_all = community_exclusion.weather_cost_geomean_without(cost, arguments.lead_window, [])
        cost_without = community_exclusion.weather_cost_geomean_without(cost, arguments.lead_window,
                                                                        excluded_community_ids)
        cost_tables.append(cost_all.merge(cost_without, on=["target", "arm"], suffixes=("_all", "_without")))
        trained_arms = [arm for arm in TRAINED_ARMS if arm in set(roster.arm)]
        advantage_all = community_exclusion.foundation_lower_than_best_trained(
            roster, arguments.tier, arguments.lead_window, FOUNDATION_ARMS, trained_arms, [])
        advantage_without = community_exclusion.foundation_lower_than_best_trained(
            roster, arguments.tier, arguments.lead_window, FOUNDATION_ARMS, trained_arms, excluded_community_ids)
        advantage_tables.append(advantage_all.merge(advantage_without, on=["target", "foundation_arm"],
                                                    suffixes=("_all", "_without")))
        lead_day_one.append(scored[scored.lead_day == "1"])

    pd.concat(roster_tables).to_csv(out_dir / "roster.csv", index=False)
    pd.concat(cost_tables).to_csv(out_dir / "weather_cost.csv", index=False)
    pd.concat(advantage_tables).to_csv(out_dir / "foundation_vs_best_trained.csv", index=False)
    pd.concat(lead_day_one).to_csv(out_dir / "lead_day_one.csv", index=False)
    provenance_writer.write_sidecar(
        out_dir / "provenance.json", entrypoint="exclude_communities_sensitivity.py", tier=arguments.tier,
        lead_day=arguments.lead_window, excluded_codes=arguments.exclude, excluded_community_ids=excluded_community_ids,
        trained_arms=TRAINED_ARMS, foundation_arms=FOUNDATION_ARMS,
        statistic="geometric mean of per-community MAE ratios; reproduction of the scored roster checked",
        inputs_sha256=inputs, device="cpu", model_class=None, seed=None)
    print(pd.concat(roster_tables).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
