"""Daylight-mask measurement of the generation contrasts of a families YAML.

Generation only; the primary contrasts stay over all hours, this only measures whether a daylight mask (solar
zenith < 85 degrees at the hour centre) would move any of them.

Per contrast, stratum (`all`, `pv`, `mixed` by `admitted_communities.csv:generation_stratum`) and level (default
`24-72h` and lead day `1`): all-hours ratio, masked ratio, the TOST verdict on log(masked ratio / all-hours ratio)
(margin +-5 %, 90 % interval, same communities and bootstrap draws), sign flips, rank flips. Also pooled R2 on
the mask (SST mean over the masked hours), the share of hours / truth / error the mask removes, and the climatology
skill when `climatology_7d` cells exist (otherwise `summary.md` states that it is absent and no skill table is
written).

Outputs under --output_dir/<family>/: `readings.csv`, `rank_flips.csv`, `rank_swaps.csv`, `r2_by_label.csv`,
`mask_channels.csv`, `per_community.csv`, `strata.csv`, `climatology_skill.csv` (when the cells exist),
`sample_log.csv`, `failed_cells.csv`, `read_log.csv`, `denominators.csv`, `evaluation_provenance.json`, `summary.md`.
Exit 2: a community lacks a selector cell. Exit 4: seed sets differ. Exit 5: the mask changed the sample.
Exit 1: nothing to score.
"""

import argparse
import logging
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.run import data_loading, provenance_writer
from rec_forecasting_benchmark.benchmark.scoring import evaluation_io, family_evaluation, inference, night_mask
from scripts.evaluation import evaluate_families, score_benchmark
from rec_forecasting_benchmark.utils.cli_lists import joined_list

LOGGER = logging.getLogger("measure_night_mask")

DEFAULT_ADMITTED = evaluate_families.DEFAULT_ADMITTED
FAMILY_START = evaluate_families.FAMILY_START


def parse_arguments(argv):
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", required=True, help="an existing families YAML; its contrasts are measured")
    parser.add_argument("--family", action="append", required=True, help="family name; repeatable")
    parser.add_argument("--output_dir", required=True, help="directory of the measurement tables")
    parser.add_argument("--communities", nargs="+", default="all", help="all | a community set of the YAML | community "
                                                                        "ids, space or comma separated")
    parser.add_argument("--common_start", default=FAMILY_START,
                        help="first origin, inclusive: none | YYYY-MM-DD (origin day, 00:00 Europe/Vienna); default: "
                             "the family's own "
                             "setting")
    parser.add_argument("--admitted_csv", default=DEFAULT_ADMITTED,
                        help="admission table of build_admitted_communities.py")
    parser.add_argument("--denominators_csv", default=None,
                        help="frozen all-hours denominator table; computed from the community series when omitted")
    parser.add_argument("--sites_csv", default=None, help="sites table; default: <data root>/sites.csv")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; overrides BENCHMARK_DATA_ROOT")
    parser.add_argument("--daylight_zenith_limit", type=float, default=night_mask.ZENITH_LIMIT_DEGREES,
                        help="solar zenith angle in degrees below which an hour is a daylight hour")
    parser.add_argument("--margin", type=float, default=inference.RELEVANCE_MARGIN,
                        help="relevance margin of the ratio, as a fraction")
    parser.add_argument("--levels", nargs="+", default=",".join(night_mask.DEFAULT_LEVELS),
                        help="space or comma separated lead-day levels; 24-72h (lead hours 24-71) is primary, 1 is "
                             "read separately")
    parser.add_argument("--source", action="append", default=[], metavar="NAME=PATH",
                        help="override a predictions directory of the YAML; repeatable")
    arguments = parser.parse_args(argv)
    arguments.communities = joined_list(arguments.communities)
    arguments.levels = joined_list(arguments.levels)
    return arguments
def summary_text(family_name: str, result: dict, fields: dict) -> str:
    """Markdown summary of one family's measurement: mask definition, climatology-skill status, selectors, failed
    cells, common sample, and (when there are readings) strata, verdict counts, readings, rank swaps, removed shares
    and pooled R2 by label."""
    table = score_benchmark.markdown_table
    status = result["climatology_skill_status"]
    readings = result.get("readings", pd.DataFrame())
    columns = ["contrast", "stratum", "lead_day", "metric", "n_communities", "ratio_all_hours", "ratio_masked",
               "shift_ratio", "shift_ci_low", "shift_ci_high", "verdict", "verdict_sup_t", "sign_flip",
               "not_applicable", "reason"]
    shown = readings[[column for column in columns if column in readings.columns]] if len(readings) else readings
    verdicts = (readings[~readings.not_applicable.astype(bool)].groupby(["stratum", "verdict"]).size().rename("n")
                .reset_index() if len(readings) else pd.DataFrame())
    sections = [
        f"# Night mask, family {family_name}\n",
        f"Generation only. Mask: solar zenith < {fields['zenith_limit_degrees']} degrees at the hour centre "
        f"(stored UTC stamp + 30 min), coordinates from `{fields['sites_csv']}`. Sample, floor and denominators "
        f"from all hours; the mask only cuts the hours of the same origins. TOST on log(masked ratio / all-hours "
        f"ratio), margin +-{100 * fields['margin']:.0f} %, {100 * night_mask.TOST_CONFIDENCE:.0f} % two-way interval "
        f"of the same draws as both ratios ({fields['n_resamples']} resamples, seed {fields['seed']}): "
        f"unchanged = inside the margin, shifted = entirely outside, undecided otherwise. Masked R2 takes the SST "
        f"mean over the masked hours. Lead hours 24-71 are level `24-72h`; lead day 1 is level `1`.\n",
        f"common start `{fields['common_start']}`, communities {fields['communities']}\n",
        f"Climatology skill: {status['status']}"
        + (f" ({status['reason']}); no skill table." if status["status"] == "absent" else
           f" (reference `{status['label']}`; `climatology_skill.csv`, masked is primary).") + "\n",
        "## Selectors read\n", table(result["read_log"]),
        "## Failed cells\n", table(result["failed_cells"]),
        "## Common sample\n", table(pd.DataFrame(result["sample_log"])),
    ]
    if "readings" in result:
        sections += ["## Strata\n", table(result["strata_sizes"]), "## Verdict counts\n", table(verdicts),
                     "## Contrast readings\n", table(shown), "## Rank swaps\n", table(result["rank_swaps"]),
                     "## Share removed by the mask\n", table(result["mask_channels"]),
                     "## Pooled R2 by label\n", table(result["r2_by_label"])]
        if "climatology_skill" in result:
            sections += ["## Climatology skill\n", table(result["climatology_skill"])]
    return "\n".join(sections)


def write_family(out_dir: pathlib.Path, family_name: str, result: dict, fields: dict) -> None:
    """Writes the non-empty CSV tables of one family's measurement and its `summary.md` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result["read_log"].to_csv(out_dir / "read_log.csv", index=False)
    result["failed_cells"].to_csv(out_dir / "failed_cells.csv", index=False)
    pd.DataFrame(result["sample_log"]).to_csv(out_dir / "sample_log.csv", index=False)
    for key, file_name in (("denominators", "denominators.csv"), ("readings", "readings.csv"),
                           ("rank_flips", "rank_flips.csv"), ("rank_swaps", "rank_swaps.csv"),
                           ("r2_by_label", "r2_by_label.csv"), ("mask_channels", "mask_channels.csv"),
                           ("per_community", "per_community.csv"), ("strata_sizes", "strata.csv"),
                           ("climatology_skill", "climatology_skill.csv")):
        if key in result and len(result[key]):
            result[key].to_csv(out_dir / file_name, index=False)
    (out_dir / "summary.md").write_text(summary_text(family_name, result, fields))


def main(argv: list[str] | None = None) -> int:
    """Measures each requested family with and without the daylight mask; returns the exit code."""
    arguments = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    argv_record = list(argv if argv is not None else sys.argv[1:])
    families_path = evaluate_families.resolve_path(arguments.families)
    families, meta = family_evaluation.load_families(families_path)
    unknown = sorted(set(arguments.family) - set(families))
    if unknown:
        raise ValueError(f"unknown families {unknown}; the YAML defines {sorted(families)}")
    sources = evaluate_families.resolve_sources(meta["sources"], arguments.source)
    admitted = pd.read_csv(evaluate_families.resolve_path(arguments.admitted_csv))
    block_ids = score_benchmark.load_block_ids(admitted)
    if arguments.data_root:
        data_loading.set_data_root(arguments.data_root)
    sites_path = evaluate_families.resolve_path(arguments.sites_csv) if arguments.sites_csv else None
    daylight_filter = night_mask.DaylightFilter(night_mask.load_sites(sites_path), arguments.daylight_zenith_limit)
    levels = tuple(level for level in arguments.levels.split(",") if level)
    status = 0
    for name in arguments.family:
        family = families[name]
        communities_by_target = family_evaluation.parse_communities_setting(
            arguments.communities, [night_mask.GENERATION], admitted, meta["community_sets"])
        try:
            result = night_mask.measure_family(
                family, sources, communities_by_target[night_mask.GENERATION], admitted, block_ids, daylight_filter,
                arguments.common_start, arguments.denominators_csv, levels, arguments.margin)
        except evaluation_io.CommunityCoverageError as error:
            LOGGER.error("%s", error)
            return 2
        except family_evaluation.SeedSetMismatchError as error:
            LOGGER.error("%s", error)
            return 4
        except night_mask.MaskChangedTheSample as error:
            LOGGER.error("%s", error)
            return 5
        sources_used = {selector.source: sources[selector.source] for selector in family.selectors.values()}
        fields = family_evaluation.provenance_fields(
            family, sources_used, families_path, argv_record, result["read_log"], result["common_start"],
            communities_by_target)
        fields.update(measurement="night_mask", sites_csv=str(sites_path),
                      zenith_limit_degrees=arguments.daylight_zenith_limit,
                      hour_centre_offset_minutes=night_mask.HOUR_CENTRE_OFFSET.total_seconds() / 60, margin=arguments.margin,
                      tost_confidence=night_mask.TOST_CONFIDENCE, levels=list(levels), n_resamples=family.n_resamples,
                      seed=family.seed, climatology_skill=result["climatology_skill_status"],
                      sst_mean_convention="over the masked hours", denominators_csv=arguments.denominators_csv,
                      admitted_csv=str(evaluate_families.resolve_path(arguments.admitted_csv)))
        out_dir = pathlib.Path(arguments.output_dir) / name
        write_family(out_dir, name, result, fields)
        provenance_writer.write_sidecar(out_dir / "evaluation_provenance.json", **fields)
        if result.get("empty"):
            LOGGER.error("family %s: no scorable rows or no origin shared by every selector", name)
            status = max(status, 1)
        LOGGER.info("written %s", out_dir)
    return status


if __name__ == "__main__":
    sys.exit(main())
