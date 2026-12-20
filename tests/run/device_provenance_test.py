"""The device and model class of a row are read off the fitted model, not off the config.

Every wrapper that can switch to cpu on its own (torch arms, Chronos, TiRex, XGBoost) is asked for
cuda while no GPU is available: the row has to say cpu. For the torch arms, Chronos and TiRex
`torch.cuda.is_available()` is patched to False; XGBoost detects the GPU itself, so its fit runs in a child
process that sees no GPU (`CUDA_VISIBLE_DEVICES=""`).
"""

import os
import pathlib
import subprocess
import sys
import time
import types

import numpy as np
import pandas as pd
import pytest
import torch

from rec_forecasting_benchmark.benchmark.run import cell_runner, grid
from rec_forecasting_benchmark.model_loading import build_model_from_config

from benchmark_grid_test import cell_of, make_context, make_spec, make_synthetic

TARGET = "total_consumption"
FEATURES = ["time", "temp", "grad"]


def configuration(model_type, device="cuda", **params):
    return {"model_type": model_type, "target_feature": TARGET, "x_features": FEATURES,
            "model_params": {"device": device, **params}}


def provenance_context(device="cuda"):
    return types.SimpleNamespace(model_config={"model_params": {"device": device}})


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.parametrize("model_type", ["LSTM", "TorchPatchTst", "TemporalFusionTransformer"])
def test_torch_arms_with_cuda_requested_and_no_gpu_record_cpu(model_type, no_gpu):
    model = build_model_from_config(configuration(model_type))
    model.network = torch.nn.Linear(2, 2).to(model.device)
    assert cell_runner.model_provenance(model, provenance_context())[0] == "cpu"


def test_chronos_with_cuda_requested_and_no_gpu_records_cpu(no_gpu):
    model = build_model_from_config(configuration("Chronos"))
    assert cell_runner.model_provenance(model, provenance_context())[0] == "cpu"


def test_tirex_with_cuda_requested_and_no_gpu_records_cpu(no_gpu):
    model = build_model_from_config(configuration("TiRex"))
    assert cell_runner.model_provenance(model, provenance_context())[0] == "cpu"


REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
XGBOOST_WITHOUT_GPU = f"""
import types
import numpy as np
import pandas as pd
from rec_forecasting_benchmark.model_loading import build_model_from_config
from rec_forecasting_benchmark.benchmark.run import cell_runner

model = build_model_from_config({{"model_type": "XGBoost", "target_feature": "{TARGET}", "x_features": {FEATURES},
                                  "model_params": {{"device": "cuda", "n_estimators": 3}}}})
rng = np.random.default_rng(0)
x = pd.DataFrame(rng.normal(size=(60, 3)), columns={FEATURES})
model.fit(x, pd.DataFrame({{"{TARGET}": rng.normal(size=60)}}))
context = types.SimpleNamespace(model_config={{"model_params": {{"device": "cuda"}}}})
print(cell_runner.__file__)
print(model.model.get_xgb_params()["device"], cell_runner.model_provenance(model, context)[0])
"""


def test_xgboost_with_cuda_requested_and_no_gpu_records_the_device_of_the_booster():
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="",
                       PYTHONPATH=os.pathsep.join(path for path in sys.path if path))
    completed = subprocess.run([sys.executable, "-c", XGBOOST_WITHOUT_GPU], env=environment, capture_output=True,
                               text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr
    module_file, devices = completed.stdout.strip().splitlines()[-2:]
    assert pathlib.Path(module_file).resolve().is_relative_to(REPOSITORY_ROOT), module_file
    requested, recorded = devices.split()
    assert requested == "cuda", "the request is still cuda"
    assert recorded == "cpu"


def fitted_tree_model(model_type, **params):
    model = build_model_from_config({"model_type": model_type, "target_feature": TARGET, "x_features": FEATURES,
                                     "model_params": params})
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(60, 3)), columns=FEATURES)
    model.fit(x, pd.DataFrame({TARGET: rng.normal(size=60)}))
    return model


def test_a_fitted_cpu_tree_model_reads_cpu_for_all_three_arms_whatever_the_config_says():
    fitted = {"XGBoost": fitted_tree_model("XGBoost", n_estimators=3),
              "LightGBM": fitted_tree_model("LightGBM", n_estimators=3, verbose=-1),
              "CatBoost": fitted_tree_model("CatBoost", iterations=3, verbose=0)}
    for model_type, model in fitted.items():
        assert cell_runner.measured_device(model, "cuda") == "cpu", model_type


def test_lightgbm_and_catboost_read_the_device_off_the_fitted_object_not_the_configuration():
    lightgbm_gpu = types.SimpleNamespace(model=types.SimpleNamespace(
        booster_=types.SimpleNamespace(params={"device_type": "cuda"})))
    lightgbm_alias = types.SimpleNamespace(model=types.SimpleNamespace(
        booster_=types.SimpleNamespace(params={"device": "gpu"})))
    catboost_gpu = types.SimpleNamespace(model=types.SimpleNamespace(get_all_params=lambda: {"task_type": "GPU"}))
    assert cell_runner.measured_device(lightgbm_gpu, "cpu") == "cuda"
    assert cell_runner.measured_device(lightgbm_alias, "cpu") == "gpu"
    assert cell_runner.measured_device(catboost_gpu, "cpu") == "cuda"


def test_an_unfitted_lightgbm_or_catboost_falls_back_to_the_configured_device():
    for model_type, params in (("LightGBM", dict(verbose=-1)), ("CatBoost", dict(verbose=0))):
        model = build_model_from_config({"model_type": model_type, "target_feature": TARGET, "x_features": FEATURES,
                                         "model_params": params})
        assert cell_runner.measured_device(model, "cuda") == "cuda"


def test_a_torch_module_parameter_beats_the_wrapper_attribute_and_the_config():
    class Wrapper:
        device = "cuda"
        network = torch.nn.Linear(2, 2, device="meta")

    assert cell_runner.model_provenance(Wrapper(), provenance_context())[0] == "meta"


def test_a_wrapper_device_attribute_is_used_without_a_module_and_reduced_to_its_type():
    for attribute in ("cuda:0", torch.device("cuda", 0), "cuda"):
        wrapper = types.SimpleNamespace(device=attribute)
        assert cell_runner.model_provenance(wrapper, provenance_context("cpu"))[0] == "cuda"


def test_a_model_that_reports_nothing_reads_as_the_configured_device_type():
    assert cell_runner.model_provenance(types.SimpleNamespace(), provenance_context("cuda:0"))[0] == "cuda"
    assert cell_runner.model_provenance(types.SimpleNamespace(), provenance_context("cpu"))[0] == "cpu"


class FakeArm:

    def __init__(self):
        self.device = torch.device("cpu")
        self.network = torch.nn.Linear(3, 2)

    def fit(self, x, y):
        pass

    def predict(self, steps, x):
        return np.ones(steps)


def fake_context(origin_end="2025-03-02"):
    hourly, weather = make_synthetic()
    context = make_context(cell_of(arm="xgboost"), make_spec(tiers=("analysis",)), hourly, weather, None,
                           "2025-03-01", origin_end)
    context.model_config["model_params"]["device"] = "cuda"
    return context


def test_the_cost_record_and_every_row_carry_the_measured_device_not_the_requested_one(monkeypatch):
    context = fake_context()
    monkeypatch.setattr(cell_runner, "build_model_from_config", lambda config: FakeArm())
    result = cell_runner.run_cell(context)
    assert result.cost["device"] == "cpu"
    assert (result.predictions["device"] == "cpu").all()
    assert (result.predictions["model_class"] == "FakeArm").all()


def test_the_cost_record_of_a_cell_without_a_fitted_model_reads_the_configured_device(monkeypatch):
    context = fake_context()

    def always_fail(*arguments, **keywords):
        raise RuntimeError("boom")

    monkeypatch.setattr(cell_runner, "fit_arm", always_fail)
    result = cell_runner.run_cell(context)
    assert result.cost["device"] == "cuda"
    assert result.cost["n_params_or_estimators"] is None


def test_size_and_failed_attempt_time_survive_a_last_origin_that_failed(monkeypatch):
    context = fake_context()
    calls = {"n": 0}

    def fit_first_origin_only(context, inputs):
        calls["n"] += 1
        if calls["n"] > 1:
            time.sleep(0.02)
            raise RuntimeError("second origin fails twice")
        return FakeArm(), 10

    monkeypatch.setattr(cell_runner, "fit_arm", fit_first_origin_only)
    result = cell_runner.run_cell(context)
    assert result.cost["n_failed_origins"] == 1 and result.cost["n_retries"] == 1
    assert result.cost["n_params_or_estimators"] == 3 * 2 + 2, "from the model of the first origin"
    assert result.cost["failed_attempt_seconds"] >= 0.04
    assert result.cost["device"] == "cpu"


def test_a_cell_that_never_fails_has_zero_failed_attempt_seconds(monkeypatch):
    monkeypatch.setattr(cell_runner, "build_model_from_config", lambda config: FakeArm())
    assert cell_runner.run_cell(fake_context()).cost["failed_attempt_seconds"] == 0.0


def test_an_arm_that_cannot_honour_the_cell_in_the_retry_aborts_the_cell(monkeypatch):
    context = fake_context()
    calls = {"n": 0}

    def fail_then_refuse(context, inputs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        if calls["n"] == 2:
            raise cell_runner.ArmCannotHonourCell("cannot")
        return FakeArm(), 1

    monkeypatch.setattr(cell_runner, "fit_arm", fail_then_refuse)
    with pytest.raises(cell_runner.ArmCannotHonourCell):
        cell_runner.run_cell(context)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_a_non_finite_prediction_raises_in_predict_arm(bad):
    context = fake_context()
    inputs, _ = cell_runner.build_origin_inputs(context, context.origins[0])
    values = np.ones(context.horizon_hours)
    values[5] = bad
    model = types.SimpleNamespace(predict=lambda steps, x: values)
    with pytest.raises(ValueError, match="non-finite"):
        cell_runner.predict_arm(model, context, inputs)


def test_a_non_finite_prediction_goes_through_retry_to_failed(monkeypatch):
    class InfiniteArm(FakeArm):
        def predict(self, steps, x):
            values = np.ones(steps)
            values[0] = np.inf
            return values

    context = fake_context()
    monkeypatch.setattr(cell_runner, "build_model_from_config", lambda config: InfiniteArm())
    result = cell_runner.run_cell(context)
    assert result.predictions["failed"].all() and result.predictions["retried"].all()
    assert result.predictions["prediction"].isna().all()
    assert not np.isinf(result.predictions["prediction"]).any()


def test_a_denominator_without_a_usable_history_is_nan_and_the_origin_is_recorded_failed(monkeypatch, caplog):
    hourly, weather = make_synthetic()
    context = make_context(cell_of(arm="xgboost", normalisation=grid.NORMALISATION_PER_METER),
                           make_spec(tiers=("analysis",)), hourly, weather, None, "2025-03-01", "2025-03-02")
    context.frame["reporting_count"] = np.nan
    fits = {"n": 0}

    def count_fits(*arguments, **keywords):
        fits["n"] += 1
        return FakeArm(), 1

    monkeypatch.setattr(cell_runner, "fit_arm", count_fits)
    with caplog.at_level("WARNING"):
        result = cell_runner.run_cell(context)
    assert np.isnan(cell_runner.issue_time_denominator(context, 800))
    assert fits["n"] == 0, "an origin without a denominator is not fitted"
    rows = result.predictions
    assert len(rows) == 2 * 72
    assert rows["failed"].all() and not rows["retried"].any()
    assert (rows["model_class"] == "failed").all()
    assert rows["prediction"].isna().all() and rows["truth"].notna().all()
    assert result.cost["n_failed_origins"] == 2
    assert "recorded failed" in caplog.text and "1.0" not in caplog.text
