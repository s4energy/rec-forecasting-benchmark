"""Split the 24-71 h error of arm pairs by local hour of day and by daily sky class
(`benchmark/scoring/error_strata.py`).

Reads the cells `cell_index.csv` lists under --predictions_dir (a grid-hash directory, or the predictions root when it
holds exactly one), keeps the arms named in --contrast, draws the intersection sample over them exactly as
`score_benchmark` does (every arm in every declared tier, no failed origin), keeps the (community, target) cells
passing the MASE denominator floor like its reports and splits lead hours 24-71. The sky class comes from the INCA
analysis irradiance the arms saw in their analysis tier and is the same for every arm and tier.

Outputs under --output_dir: `strata_contrasts.csv` (one row per stratum and contrast, `all_hours` the whole
24-71 h: geometric-mean MAE ratio, weather-block bootstrap interval, same-sign count, median MAEs, the
reference's error share),
`strata_errors.csv` (per community), `sky_index.csv`, `sample_log.csv`, `summary.md`, `run_environment.json`.

The tables go flat into --output_dir. The paper ran one target per call, with the contrasts of that target:
`--targets <target> --output_dir <root>/<target>`. `make_error_strata_figure.py` and `tabulate_absolute_errors.py`
read that layout: pass `<root>` as their --strata_dir.
"""

import argparse
import logging
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.scoring import error_strata, evaluation_io, scoring
from rec_forecasting_benchmark.benchmark.run.data_loading import (load_analysis_weather, load_site_coordinate,
                                                                  set_data_root)
from rec_forecasting_benchmark.benchmark.run.persistence import write_run_environment
from rec_forecasting_benchmark.data_preprocessing.clear_sky import get_clear_sky_irradiance
from scripts.evaluation import score_benchmark
from rec_forecasting_benchmark.utils.cli_lists import joined_list, split_list

LOGGER = logging.getLogger("stratify_errors")


def parse_contrast(token: str) -> tuple[str, str]:
    """Parses an `ARM:REFERENCE` token of --contrast into (arm, reference)."""
    arm, separator, reference = token.partition(":")
    if not separator or not arm or not reference:
        raise argparse.ArgumentTypeError(f"--contrast takes ARM:REFERENCE, got {token!r}")
    return arm, reference


def select_frames(frames, arms, roster_window: str, normalisation: str, communities=None, targets=None) -> list:
    """The prediction frames of `arms` in the roster window and normalisation, optionally only these communities
    and targets (None keeps all)."""
    selected = []
    for frame in frames:
        first = frame.iloc[0]
        if first.arm not in arms or first.window != roster_window or first[scoring.NORMALISATION_COLUMN] != normalisation:
            continue
        if communities is not None and int(first.community_id) not in communities:
            continue
        if targets is not None and first.target not in targets:
            continue
        selected.append(frame)
    return selected


def select_cell_index(index: pd.DataFrame, arms, roster_window: str, normalisation: str, communities=None,
                      targets=None) -> pd.DataFrame:
    """The `cell_index.csv` rows to read: same filter as `select_frames`, applied before any cell is loaded."""
    keep = index.arm.isin(arms) & (index.window == roster_window) & (index.normalisation == normalisation)
    if communities is not None:
        keep &= index.community_id.isin(communities)
    if targets is not None:
        keep &= index.target.isin(targets)
    return index[keep]


def read_selected_predictions(predictions_dir, arms, roster_window: str, normalisation: str, communities=None,
                              targets=None) -> list:
    """Prediction frames of `arms` at the roster window and normalisation, read through `cell_index.csv`
    when it exists (only the selected cells are loaded), else from every table of `predictions_dir`."""
    grid_dir = score_benchmark.resolve_predictions_dir(predictions_dir)
    index_path = grid_dir / score_benchmark.CELL_INDEX_FILE
    if index_path.is_file():
        index = select_cell_index(pd.read_csv(index_path), arms, roster_window, normalisation, communities, targets)
        frames = score_benchmark.read_indexed_predictions(grid_dir, index)
    else:
        frames = score_benchmark.read_predictions(predictions_dir)
    return select_frames(frames, arms, roster_window, normalisation, communities, targets)


def sky_index_table(community_ids, dates_by_community: dict) -> pd.DataFrame:
    """Daily clear-sky index and tercile sky class per community on the given local dates (Europe/Vienna), from
    the analysis irradiance `grad` and the clear-sky irradiance at the community's site."""
    frames = []
    for community_id in community_ids:
        lat, lon = load_site_coordinate(community_id)
        weather = load_analysis_weather(community_id, weather_columns=["grad"]).set_index("time").grad
        clear_sky = get_clear_sky_irradiance(weather.index, f"{lat},{lon}")
        index = error_strata.daily_clear_sky_index(weather, clear_sky)
        index = index[index.index.isin(dates_by_community[community_id])]
        frames.append(index.rename_axis("local_date").reset_index().assign(community_id=community_id))
    return error_strata.sky_classes(pd.concat(frames, ignore_index=True))


def main(argv: list[str] | None = None) -> int:
    """Splits the errors of the --contrast pairs by local hour and sky class and writes the strata tables; returns
    the exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions_dir", required=True,
                        help="predictions root with one grid-hash directory, or that grid-hash directory")
    parser.add_argument("--contrast", action="append", type=parse_contrast, required=True,
                        help="ARM:REFERENCE, repeatable; the first reference anchors the sample like a control")
    parser.add_argument("--roster_window", required=True, help="training window of the cells, e.g. 26w")
    parser.add_argument("--normalisation", default=scoring.RAW_NORMALISATION, help="normalisation of the cells")
    parser.add_argument("--tiers", nargs="+", default=["analysis", "aifs"], help="weather tiers read")
    parser.add_argument("--admitted_csv", default="outputs/admitted_communities.csv",
                        help="admission table of build_admitted_communities.py")
    parser.add_argument("--denominators_csv", default=None,
                        help="score_benchmark's denominators.csv; computed from the community series when absent")
    parser.add_argument("--communities", nargs="+", default=None,
                        help="community ids, space or comma separated; default all cells")
    parser.add_argument("--targets", nargs="+", default=None, help="default both targets")
    parser.add_argument("--output_dir", required=True,
                        help="directory of the strata tables, written flat; run once per target with "
                             "--output_dir <root>/<target> for the --strata_dir of make_error_strata_figure.py and "
                             "tabulate_absolute_errors.py")
    # required: without it the strata would cover every origin from the window start, not the common sample the
    # scored roster starts at
    parser.add_argument("--common_start", required=True,
                        help="first origin, inclusive: 'auto' (latest first origin of the control arm, as "
                             "evaluate_benchmark), "
                             "'none' or an origin day YYYY-MM-DD")
    parser.add_argument("--control_arm", default="seasonal_naive_168", help="control arm for --common_start auto")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md; overrides "
                                                          "BENCHMARK_DATA_ROOT")
    arguments = parser.parse_args(argv)
    arguments.tiers = split_list(arguments.tiers)
    arguments.communities = joined_list(arguments.communities)
    arguments.targets = split_list(arguments.targets)
    if arguments.data_root:
        set_data_root(arguments.data_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    contrasts = arguments.contrast
    arms = sorted({arm for pair in contrasts for arm in pair})
    block_ids = score_benchmark.load_block_ids(pd.read_csv(arguments.admitted_csv))

    communities = ({int(token) for token in arguments.communities.split(",")}
                   if arguments.communities else None)
    frames = read_selected_predictions(arguments.predictions_dir, arms, arguments.roster_window,
                                       arguments.normalisation, communities, arguments.targets)
    missing_arms = sorted(set(arms) - {frame.arm.iloc[0] for frame in frames})
    if missing_arms:
        LOGGER.error("no cells for the arms %s", missing_arms)
        return 1
    common_start = evaluation_io.resolve_common_start(arguments.common_start, frames, arguments.control_arm,
                                                      arguments.roster_window, arguments.normalisation)
    frames = [frame for frame in evaluation_io.restrict_to_start(frames, common_start) if len(frame)]
    LOGGER.info("common start %s", common_start)
    origin_stats = scoring.origin_statistics(frames)
    report = {}
    sample, removed = scoring.common_sample(origin_stats, arms, "intersection", contrasts[0][1],
                                            tiers=arguments.tiers, report=report)
    sample_keys = ["community_id", "target", "window", scoring.NORMALISATION_COLUMN, "origin"]
    kept_keys = sample[sample_keys].drop_duplicates()
    pd.DataFrame([dict(arms=" ".join(arms), tiers=" ".join(arguments.tiers), removed_keys=removed,
                       kept_keys=len(kept_keys), common_start=common_start, **report)]).to_csv(
        out_dir / "sample_log.csv", index=False)

    # the (community, target) cells score_benchmark reports: those passing the MASE denominator floor
    community_targets = [tuple(key)
                         for key in kept_keys[["community_id", "target"]].drop_duplicates().itertuples(index=False)]
    denominators = score_benchmark.load_denominators(community_targets, arguments.denominators_csv)
    reportable = denominators.loc[denominators.passes_floor, ["community_id", "target"]].merge(
        pd.DataFrame(community_targets, columns=["community_id", "target"]), on=["community_id", "target"], how="inner")
    LOGGER.info("denominator floor: %d of %d (community, target) cells reportable", len(reportable),
                len(community_targets))

    rows = scoring.prepare_predictions(pd.concat(frames, ignore_index=True))
    rows = rows[rows.tier.isin(arguments.tiers)].merge(kept_keys, on=sample_keys, how="inner")
    rows = rows.merge(reportable, on=["community_id", "target"], how="inner")
    rows = error_strata.lead_days_two_and_three(rows)
    rows[error_strata.HOUR_STRATUM] = error_strata.local_hour(rows.time)
    rows["local_date"] = error_strata.local_date(rows.time)
    rows[error_strata.ALL_STRATUM] = error_strata.ALL_HOURS_LABEL
    LOGGER.info("%d rows at lead hours 24-71 on %d sample keys", len(rows), len(kept_keys))

    dates_by_community = rows.groupby("community_id").local_date.agg(set).to_dict()
    sky_index = sky_index_table(sorted(dates_by_community), dates_by_community)
    sky_index.to_csv(out_dir / "sky_index.csv", index=False)
    rows = rows.merge(sky_index[["community_id", "local_date", error_strata.SKY_STRATUM]],
                      on=["community_id", "local_date"],
                      how="left")

    errors = pd.concat([error_strata.stratum_errors(rows, error_strata.ALL_STRATUM),
                        error_strata.stratum_errors(rows, error_strata.HOUR_STRATUM),
                        error_strata.stratum_errors(rows, error_strata.SKY_STRATUM)], ignore_index=True)
    errors.to_csv(out_dir / "strata_errors.csv", index=False)
    table = error_strata.stratum_contrasts(errors, block_ids, contrasts)
    table.to_csv(out_dir / "strata_contrasts.csv", index=False)

    write_run_environment(out_dir.parent, out_dir.name, extra=dict(
        entrypoint="stratify_errors", argv=" ".join(argv if argv is not None else sys.argv[1:]),
        contrasts=[":".join(pair) for pair in contrasts], roster_window=arguments.roster_window,
        normalisation=arguments.normalisation, tiers=arguments.tiers, lead_days=list(error_strata.LEAD_DAYS),
        communities=arguments.communities, targets=arguments.targets, common_start=str(common_start)))

    columns = ["target", "tier", "stratum", "arm", "reference", "ratio", "ci_low", "ci_high", "n_same_sign",
               "n_communities", "n_without_positive_mae", "reference_mae_median", "reference_error_share"]
    sections = ["# Error strata, lead hours 24-71\n",
                f"predictions `{arguments.predictions_dir}`, window `{arguments.roster_window}`, normalisation "
                f"`{arguments.normalisation}`, tiers {arguments.tiers}, sample keys {len(kept_keys)} "
                f"(removed {removed}). Ratio = geometric mean over communities of MAE arm / MAE reference.\n"]
    for kind in (error_strata.ALL_STRATUM, error_strata.SKY_STRATUM, error_strata.HOUR_STRATUM):
        part = table[table.stratum_kind == kind]
        sections += [f"## {kind}\n", score_benchmark.markdown_table(part[columns], digits=3)]
    (out_dir / "summary.md").write_text("\n".join(sections))
    print("\n".join(sections))
    return 0


if __name__ == "__main__":
    sys.exit(main())
