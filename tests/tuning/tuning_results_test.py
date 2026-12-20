"""The shipped tuning results: every record passes the transfer-record validator, carries no read-out and only the
paper's community ids (C01..C23 = 1..23, docs/id_mapping.md), and the tuned grids read them by default, so each
placeholder cell of a tuned arm resolves without a tuning run (LightGBM has no record)."""

import json
import pathlib
import re

import pytest
import yaml
from rec_forecasting_benchmark.benchmark.tuning import tuned_parameters
from rec_forecasting_benchmark.benchmark.run.grid import arm_min_origin_date
from rec_forecasting_benchmark.benchmark.tuning.tuning_transfer import (TRANSFER_RECORD_SCHEMA, read_transfer_record,
                                                                        validate_transfer_record)
from rec_forecasting_benchmark.benchmark.tuning.tuning_windows import load_rule

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config" / "journal_benchmark"
RESULTS_DIR = CONFIG_DIR / "tuning_results"
TARGETS = ("consumption", "generation")
GRID_RULES = {"grid_tuning.yaml": "tuning_rule.yaml", "grid_lstm_capacity.yaml": "tuning_rule_lstm_capacity.yaml"}
RECORDS = sorted(RESULTS_DIR.glob("*/transfer_record_*.json"))
PAPER_COMMUNITIES = 23


def test_the_ten_records_of_the_paper_are_shipped():
    assert [str(path.relative_to(RESULTS_DIR)) for path in RECORDS] == sorted(
        [f"main/transfer_record_{arm}_{target}.json" for arm in ("xgboost", "catboost", "lstm", "patchtst")
         for target in TARGETS] + [f"lstm_capacity/transfer_record_lstm_{target}.json" for target in TARGETS])


@pytest.mark.parametrize("path", RECORDS, ids=lambda path: str(path.relative_to(RESULTS_DIR)))
def test_every_record_passes_the_validator_and_names_its_file(path):
    record = read_transfer_record(path)
    assert record["schema"] == TRANSFER_RECORD_SCHEMA
    assert path.name == f"transfer_record_{record['arm']}_{record['target']}.json"
    label = path.parent.name
    for name in ("study_records", "check_cells"):
        assert all(key.startswith(f"outputs/tuning/{label}/") for key in record[name])
    strings = re.findall(r'"([^"]*)"', path.read_text())
    # no absolute paths and no raw community ids of the source data
    assert not [text for text in strings if text.startswith("/") or re.search(r"org\d", text)]


@pytest.mark.parametrize("path", RECORDS, ids=lambda path: str(path.relative_to(RESULTS_DIR)))
def test_records_carry_no_read_out_and_only_paper_community_ids(path):
    record = read_transfer_record(path)
    assert "readout" not in record
    ids = {*record["local"], *record["loco"], *record["n_trials"]["local"], record["donor"],
           *(entry["donor"] for entry in record["loco"].values())} - {"default"}
    assert ids and all(community.isdigit() and 1 <= int(community) <= PAPER_COMMUNITIES for community in ids)


def test_the_validator_accepts_a_record_without_read_out_and_checks_one_that_has_it():
    tree_record = read_transfer_record(RESULTS_DIR / "main" / "transfer_record_xgboost_consumption.json")
    net_record = read_transfer_record(RESULTS_DIR / "main" / "transfer_record_lstm_consumption.json")
    validate_transfer_record(dict(tree_record, readout={"hp": {}, "fs": {}}))
    validate_transfer_record(dict(net_record, readout={"hp": {}}))
    with pytest.raises(ValueError, match="readout must be an object"):
        validate_transfer_record(dict(tree_record, readout=[]))
    with pytest.raises(ValueError, match="net record carries no fs read-out"):
        validate_transfer_record(dict(net_record, readout={"fs": {}}))


@pytest.mark.parametrize("grid_name", sorted(GRID_RULES))
def test_tuned_grids_resolve_every_placeholder_cell_from_the_shipped_records(grid_name, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    spec = yaml.safe_load((CONFIG_DIR / "grids" / grid_name).read_text())
    rule = load_rule(CONFIG_DIR / "tuning" / GRID_RULES[grid_name])
    resolved_cells = 0
    for arm, arm_spec in spec["arms"].items():
        for target in TARGETS:
            path = tuned_parameters.tuned_record_path(arm_spec, target)
            assert path.parent.resolve().is_relative_to(RESULTS_DIR)
            if arm_spec["config_stem"] == "lightgbm":
                assert not path.exists()
                continue
            record = json.loads(path.read_text())
            for community_id in arm_spec["communities"][target]:
                resolved = tuned_parameters.resolve_tuned_parameters(arm_spec, community_id, target, rule)
                tuned_parameters.check_tuning_end(resolved, arm_min_origin_date(spec, arm), rule)
                stage = arm_spec["tuned_parameters"]["stage"]
                entries = record["local"] if arm_spec["tuned_parameters"]["source"] == "local" else record["loco"]
                assert resolved["tuned_parameters"] == entries[str(community_id)][stage]
                resolved_cells += 1
    assert resolved_cells > 0
