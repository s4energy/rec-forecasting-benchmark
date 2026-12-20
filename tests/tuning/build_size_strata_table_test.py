"""`build_size_strata_table.py` writes the input of `evaluate_families.py --size_strata_csv` for the admitted
communities: one finite value per community, read back with the strata of the tuning rule, and a rerun with the
same inputs leaves the file as it is."""

import pathlib

import numpy as np
import pandas as pd
import pytest
from rec_forecasting_benchmark.benchmark.run import data_loading
from rec_forecasting_benchmark.benchmark.scoring import family_evaluation
from scripts.tuning import build_size_strata_table
from scripts.data import make_synthetic_data

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RULE = REPO_ROOT / "config" / "journal_benchmark" / "tuning" / "tuning_rule.yaml"


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "synthetic"
    assert make_synthetic_data.main(["--output_dir", str(root)]) == 0
    yield root
    data_loading.set_data_root(None)


def test_size_strata_table_of_the_admitted_communities(data_root, tmp_path):
    admitted = tmp_path / "admitted_communities.csv"
    pd.DataFrame(dict(community_id=[1, 2, 3], admitted_consumption=[True, False, True],
                      admitted_generation=[True, False, False])).to_csv(admitted, index=False)
    output_dir = tmp_path / "strata"
    arguments = ["--data_root", str(data_root), "--admitted_csv", str(admitted), "--tuning_rule", str(RULE),
                 "--output_dir", str(output_dir)]
    assert build_size_strata_table.main(arguments) == 0
    path = output_dir / "size_strata_meters_mean_last_prewindow_week.csv"
    table = pd.read_csv(path)
    assert list(table.columns) == ["community_id", "meters_mean_last_prewindow_week"]
    assert table.community_id.tolist() == [1, 3]
    assert np.isfinite(table.meters_mean_last_prewindow_week).all()
    definition = family_evaluation.size_strata_definition(RULE)
    strata = family_evaluation.size_stratum_of(table, definition, [1, 3])
    assert set(strata.values()) <= set(definition["labels"])
    assert (output_dir / f"{path.name}.provenance.json").is_file()
    written = path.read_bytes()
    assert build_size_strata_table.main(arguments) == 0
    assert path.read_bytes() == written
