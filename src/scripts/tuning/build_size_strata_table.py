"""Size-strata table of the admitted communities, the input of `evaluate_families.py --size_strata_csv`.

    PYTHONPATH=src python src/scripts/tuning/build_size_strata_table.py --data_root data \
        --admitted_csv outputs/admitted_communities.csv --output_dir outputs/strata

Writes `<output_dir>/size_strata_<variable>.csv` (`community_id` and the tuning rule's `strata.size.variable`) and a
provenance sidecar `<same name>.provenance.json`. The variable is computed as the tuning transfer computes it
(`tuning_transfer.size_strata_table`: mean reporting meter count over the 168 hours before the rule's tuning end) for
every community admitted for any target. A community whose week before the tuning end is incomplete is refused. An
existing output with other content is refused, never overwritten. Floats are written so that they read back exactly
with `float_precision="round_trip"`; the run refuses if pandas' default parser, which may differ in the last ulp,
would move a community to another stratum.
"""

import argparse
import io
import logging
import pathlib
import sys

import pandas as pd

from rec_forecasting_benchmark.benchmark.run import data_loading, provenance_writer
from rec_forecasting_benchmark.benchmark.scoring import family_evaluation
from rec_forecasting_benchmark.benchmark.tuning import tuning_transfer, tuning_windows

LOGGER = logging.getLogger("build_size_strata_table")
DEFAULT_RULE = "config/journal_benchmark/tuning/tuning_rule.yaml"


def admitted_communities(path) -> list[int]:
    """Communities admitted for any target"""
    admitted = pd.read_csv(path)
    target_columns = [f"admitted_{target}" for target in tuning_transfer.TARGETS]
    chosen = admitted[target_columns].astype(bool).any(axis=1)
    return sorted(int(community) for community in admitted.loc[chosen, "community_id"])


def table_csv_text(table: pd.DataFrame, rule_path) -> str:
    """CSV text whose floats read back exactly with the round-trip parser and whose size strata are the same when
    read with pandas' default parser"""
    text = table.to_csv(index=False)
    if not pd.read_csv(io.StringIO(text), float_precision="round_trip").equals(table):
        raise ValueError("the size strata table does not read back exactly from its CSV text")
    definition = family_evaluation.size_strata_definition(rule_path)
    communities = [int(community) for community in table["community_id"]]
    if (family_evaluation.size_stratum_of(pd.read_csv(io.StringIO(text)), definition, communities)
            != family_evaluation.size_stratum_of(table, definition, communities)):
        raise ValueError("the default CSV parser moves a community to another size stratum")
    return text


def main(argv: list[str] | None = None) -> int:
    """Computes the size variable of the admitted communities and writes the table and its sidecar."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tuning_rule", default=DEFAULT_RULE, help="tuning rule with `strata.size` and the tuning end")
    parser.add_argument("--admitted_csv", default="outputs/admitted_communities.csv",
                        help="admission table of build_admitted_communities.py")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md")
    parser.add_argument("--output_dir", default="outputs/strata", help="directory of the table and its sidecar")
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if arguments.data_root:
        data_loading.set_data_root(arguments.data_root)
    rule = tuning_windows.load_rule(arguments.tuning_rule)
    communities = admitted_communities(arguments.admitted_csv)
    table = tuning_transfer.size_strata_table(rule, communities)
    if table.attrs["incomplete_week"]:
        raise ValueError(f"incomplete weeks before the tuning end: {table.attrs['incomplete_week']}")

    variable = tuning_transfer.SIZE_STRATA_VARIABLE
    output_dir = pathlib.Path(arguments.output_dir)
    output_path = output_dir / f"size_strata_{variable}.csv"
    text = table_csv_text(table, arguments.tuning_rule)
    if output_path.exists() and output_path.read_text() != text:
        raise FileExistsError(f"{output_path} exists with other content; move it away before rebuilding")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text)
    community_files = {community: data_loading.community_file(community) for community in communities}
    provenance_writer.write_sidecar(
        output_dir / f"{output_path.name}.provenance.json",
        argv=sys.argv if argv is None else ["build_size_strata_table.py", *argv], variable=variable,
        tuning_end=tuning_transfer.tuning_end_text(rule), window_hours=tuning_transfer.METERS_WINDOW_HOURS,
        n_communities=len(table),
        week_hours={str(community): hours for community, hours in table.attrs["week_hours"].items()},
        output_sha256=provenance_writer.file_sha256(output_path),
        rule=dict(path=arguments.tuning_rule, sha256=provenance_writer.file_sha256(arguments.tuning_rule)),
        admitted=dict(path=arguments.admitted_csv, sha256=provenance_writer.file_sha256(arguments.admitted_csv)),
        community_files={str(community): dict(path=str(path), sha256=provenance_writer.file_sha256(path))
                         for community, path in community_files.items()})
    LOGGER.info("%d communities, written %s", len(table), output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
