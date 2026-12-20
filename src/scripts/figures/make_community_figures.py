"""Per-community ratio strips from finished score tables.

Reads `--scores_dir/<target>/<sample>/` for consumption and generation (`roster.csv`,
`breakdown/per_community_roster.csv`, `weather_cost.csv`, `breakdown/per_community_weather_cost.csv`,
`evaluation_provenance.json`) and the community table. The control arm is read from the provenance of both
targets (they must agree), dropped from the ratio figure and named in its x label; it is never assumed.
Every pooled ratio drawn must equal the geometric mean of the per-community ratios drawn.

Outputs under --output_dir: `fig_ratio_per_community_<tier>` and `fig_forecast_weather_ratio_per_community` (each
`.pdf`, `.png` and a `_data.csv` with `community_code`, never a community id) and `community_figures_provenance.json`.
"""

import argparse
import json
import logging
import pathlib
import sys

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

from rec_forecasting_benchmark.benchmark.figures import community_figures, evaluation_figures
from rec_forecasting_benchmark.benchmark.scoring import evaluation_io
from rec_forecasting_benchmark.benchmark.run import provenance_writer
from rec_forecasting_benchmark.utils.cli_lists import split_list

LOGGER = logging.getLogger("make_community_figures")

DEFAULT_ARM_ORDER = ["seasonal_naive_168", "climatology_7d", "ridge", "sarimax", "xgboost", "lightgbm", "catboost",
                     "lstm", "patchtst", "tft", "tirex2", "chronos2", "timestral_209m"]
WEATHER_X_LABEL = "MAE ratio, AIFS over analysis weather (log scale)"


def parse_arguments(argv):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores_dir", required=True, help="root holding consumption/ and generation/")
    parser.add_argument("--sample", default=evaluation_io.COMMON_ORIGINS_SAMPLE,
                        help="sample subdirectory below <scores_dir>/<target>/, the evaluate_benchmark.py output")
    parser.add_argument("--community_table_csv", required=True, help="community table of build_community_table.py")
    parser.add_argument("--generation_strata_csv", default=None,
                        help="community_id, generation_stratum; default the community table")
    parser.add_argument("--tier", default="aifs", help="weather tier of the ratios")
    parser.add_argument("--lead_window", default="24-72h", help="lead window of the ratios (24-72h: lead hours 24-71)")
    parser.add_argument("--arm_order", nargs="+", default=DEFAULT_ARM_ORDER, help="arms drawn, in this order")
    parser.add_argument("--output_dir", required=True, help="directory of the figures")
    return parser.parse_args(argv)


def read_control_arm(scores_dir: pathlib.Path, sample: str) -> str:
    """The control arm recorded in the evaluation provenance of both targets; raises if the targets disagree."""
    control = {}
    for target in evaluation_figures.TARGETS:
        provenance = json.loads((scores_dir / target / sample / "evaluation_provenance.json").read_text())
        control[target] = provenance["control_arm"]
    if len(set(control.values())) != 1:
        raise ValueError(f"the control arm differs between targets: {control}")
    return next(iter(control.values()))


def read_per_target(scores_dir: pathlib.Path, sample: str, relative_path: str) -> pd.DataFrame:
    """One table of the evaluation (`relative_path` below `<scores_dir>/<target>/<sample>/`) for both targets,
    concatenated; `lead_day` is read as text."""
    return pd.concat([pd.read_csv(scores_dir / target / sample / relative_path, dtype={"lead_day": str})
                      for target in evaluation_figures.TARGETS], ignore_index=True)


def attach_codes_and_strata(per_community: pd.DataFrame, community_table: pd.DataFrame,
                            strata: pd.DataFrame) -> pd.DataFrame:
    """Adds `community_code` and `generation_stratum` to the per-community rows; a community missing from the
    community table raises."""
    codes = community_table.set_index("community_id").community_code
    stratum = strata.set_index("community_id").generation_stratum
    unknown = sorted(set(per_community.community_id) - set(codes.index))
    if unknown:
        raise KeyError(f"communities {unknown} are not in the community table")
    return per_community.assign(community_code=per_community.community_id.map(codes),
                                generation_stratum=per_community.community_id.map(stratum))


def write_strip_figure(per_community: pd.DataFrame, summary: pd.DataFrame, arm_order: list[str], x_label: str,
                       out_stem: pathlib.Path, pooled_label: str = "AvgRelMAE, 95 % interval") -> None:
    """Draws the per-community ratio strips with the pooled ratio per arm, saves the figure under `out_stem` and
    writes the plotted rows to `<out_stem>_data.csv` (codes only, no community id)."""
    fig = community_figures.plot_ratio_strips_by_target(per_community, summary, arm_order, x_label,
                                                        pooled_label=pooled_label)
    evaluation_figures.save_figure(fig, out_stem)
    plt.close(fig)
    plotted = per_community.assign(kind="community")
    pooled = summary[summary.arm.isin(arm_order)].assign(kind="pooled")
    pd.concat([plotted.drop(columns=["community_id"]), pooled], ignore_index=True).to_csv(
        out_stem.parent / f"{out_stem.name}_data.csv", index=False)


def main(argv=None) -> None:
    """Draws the per-community ratio figure and the forecast-weather ratio figure and writes their provenance."""
    arguments = parse_arguments(argv)
    arguments.arm_order = split_list(arguments.arm_order)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    scores_dir = pathlib.Path(arguments.scores_dir)
    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    community_table = pd.read_csv(arguments.community_table_csv)
    strata = pd.read_csv(arguments.generation_strata_csv) if arguments.generation_strata_csv else community_table
    control_arm = read_control_arm(scores_dir, arguments.sample)
    LOGGER.info("control arm read from the provenance: %s", control_arm)
    ratio_arms = [arm for arm in arguments.arm_order if arm != control_arm]

    per_community = read_per_target(scores_dir, arguments.sample, "breakdown/per_community_roster.csv")
    per_community = per_community[(per_community.tier == arguments.tier)
                                  & (per_community.lead_day == arguments.lead_window)]
    summary = read_per_target(scores_dir, arguments.sample, "roster.csv")
    summary = summary[(summary.tier == arguments.tier) & (summary.lead_day == arguments.lead_window)]
    per_community = attach_codes_and_strata(per_community[per_community.arm.isin(ratio_arms)], community_table, strata)
    write_strip_figure(per_community, summary[summary.arm.isin(ratio_arms)], ratio_arms,
                       f"MAE ratio to {control_arm} (log scale)", out_dir / f"fig_ratio_per_community_{arguments.tier}")

    weather = read_per_target(scores_dir, arguments.sample, "breakdown/per_community_weather_cost.csv")
    weather = weather[weather.lead_day == arguments.lead_window]
    weather_summary = read_per_target(scores_dir, arguments.sample, "weather_cost.csv")
    weather_summary = weather_summary[(weather_summary.lead_day == arguments.lead_window)
                                      & ~weather_summary.not_applicable.astype(bool)]
    weather_arms = [arm for arm in arguments.arm_order if arm in set(weather.arm)]
    weather = attach_codes_and_strata(weather[weather.arm.isin(weather_arms)], community_table, strata)
    write_strip_figure(weather, weather_summary[weather_summary.arm.isin(weather_arms)], weather_arms,
                       WEATHER_X_LABEL, out_dir / "fig_forecast_weather_ratio_per_community",
                       pooled_label="forecast-weather ratio over communities, 95 % interval")

    provenance_writer.write_sidecar(
        out_dir / "community_figures_provenance.json",
        inputs=dict(scores_dir=str(scores_dir), community_table_csv=arguments.community_table_csv,
                    strata_csv=arguments.generation_strata_csv),
        arguments=dict(tier=arguments.tier, lead_day=arguments.lead_window, arm_order=arguments.arm_order),
        control_arm=control_arm, ratio_arms=ratio_arms, weather_arms=weather_arms)
    LOGGER.info("figures written to %s", out_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
