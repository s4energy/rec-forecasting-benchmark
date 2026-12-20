"""Error by local hour of day per target.

    PYTHONPATH=src python src/scripts/figures/make_error_strata_figure.py \
        --strata_dir <stratify_errors.py output_dir> \
        --arms seasonal_naive_168 catboost lstm timestral_209m --output_dir <dir>

Reads `<strata_dir>/<target>/strata_errors.csv` (`stratify_errors.py`) and plots, per target, the median over
communities of the MAE at each local hour in percent of the community's mean level over all evaluated hours
(`error_strata.hourly_normalised_mae`). Writes `fig_error_by_hour.pdf/.png`, the plotted rows as
`fig_error_by_hour_data.csv` and `fig_error_by_hour_provenance.json`.
"""

import argparse
import pathlib
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.benchmark.scoring import error_strata
from rec_forecasting_benchmark.benchmark.figures import evaluation_figures
from rec_forecasting_benchmark.benchmark.run import provenance_writer
from rec_forecasting_benchmark.utils.cli_lists import split_list


def main() -> None:
    """Draws the error-by-hour figure from the strata errors of both targets and writes its data and provenance."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strata_dir", required=True,
                        help="output directory of stratify_errors.py (one subdirectory per target)")
    parser.add_argument("--arms", nargs="+", required=True, help="arms drawn")
    parser.add_argument("--tier", default="aifs", help="weather tier drawn")
    parser.add_argument("--output_dir", required=True, help="directory of the figure")
    arguments = parser.parse_args()
    arguments.arms = split_list(arguments.arms)
    strata_dir, out_dir = pathlib.Path(arguments.strata_dir), pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [strata_dir / target / "strata_errors.csv" for target in evaluation_figures.TARGETS]
    errors = pd.concat([pd.read_csv(source) for source in sources], ignore_index=True)
    hourly = error_strata.hourly_normalised_mae(errors, arguments.tier, arguments.arms)
    missing = sorted(set(arguments.arms) - set(hourly.arm))
    if missing:
        raise ValueError(f"arms without hourly rows: {missing}")
    hourly.to_csv(out_dir / "fig_error_by_hour_data.csv", index=False)
    figure = evaluation_figures.plot_hourly_normalised_mae(hourly, arguments.arms)
    evaluation_figures.save_figure(figure, out_dir / "fig_error_by_hour")
    provenance_writer.write_sidecar(out_dir / "fig_error_by_hour_provenance.json", argv=sys.argv[1:],
                                    inputs=[str(source) for source in sources], tier=arguments.tier,
                                    arms=arguments.arms)
    print(hourly.groupby(["target", "arm"])["n_communities"].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
