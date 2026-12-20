"""Reads an arm's model config and builds the model class its `model_type` names"""

import os
from typing import Any

import yaml
from rec_forecasting_benchmark.models.chronos_model import ChronosModel
from rec_forecasting_benchmark.models.tirex_model import TiRexModel
from rec_forecasting_benchmark.models.timestral_model import TimestralModel
from rec_forecasting_benchmark.models.lstm_model import LSTMModel
from rec_forecasting_benchmark.models.seasonal_naive_model import SeasonalNaiveModel
from rec_forecasting_benchmark.models.climatology_model import ClimatologyModel
from rec_forecasting_benchmark.models.linear_regression_model import LinearRegressionModel
from rec_forecasting_benchmark.models.sarimax_model import SarimaxModel
from rec_forecasting_benchmark.models.patch_tst_model import TorchPatchTstModel
from rec_forecasting_benchmark.models.temporal_fusion_transformer_model import TemporalFusionTransformerModel
from rec_forecasting_benchmark.models.BaseModel import (
    BaseModel,
    CatBoostModel,
    LightGBMModel,
    XGBoostModel,
)


def load_modelconfig_from_local_yaml(filepath: str, base_path: str = "") -> dict:
    """Loads a model config YAML file into a dict with lower-cased keys and numeric strings converted."""
    fullpath = os.path.join(base_path, filepath)
    with open(fullpath, "r", encoding="utf-8") as yaml_file:
        yaml_data = yaml.load(yaml_file, Loader=yaml.FullLoader)

    return recursively_convert(yaml_data)


def convert_value(val: Any) -> Any:
    """Try to convert a string to int or float if possible."""
    if isinstance(val, str):
        try:
            if "." in val:
                return float(val)
            else:
                return int(val)
        except ValueError:
            return val
    return val


def recursively_convert(d: Any) -> Any:
    """Lower-cases dict keys and converts numeric strings, recursively"""
    if isinstance(d, dict):
        return {k.lower(): recursively_convert(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [recursively_convert(v) for v in d]
    else:
        return convert_value(d)


def build_model_from_config(config_dict: dict) -> BaseModel:
    """Builds the arm named by `config_dict["model_type"]` from `x_features`, `target_feature` and `model_params`.

    Raises:
        ValueError: `model_type` is not one of the registered types (XGBoost, LightGBM, CatBoost, TiRex, Timestral,
            Chronos, LSTM, SeasonalNaive, Climatology, LinearRegression, SARIMAX, TorchPatchTst,
            TemporalFusionTransformer).
    """
    model_type = config_dict.get("model_type")

    if model_type == "XGBoost":
        return XGBoostModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
    )   

    elif model_type == "LightGBM":
        return LightGBMModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "CatBoost":
        return CatBoostModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "TiRex":
        return TiRexModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "Timestral":
        return TimestralModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "Chronos":
        return ChronosModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "LSTM":
        return LSTMModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "SeasonalNaive":
        return SeasonalNaiveModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "Climatology":
        return ClimatologyModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "LinearRegression":
        return LinearRegressionModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "SARIMAX":
        return SarimaxModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "TorchPatchTst":
        return TorchPatchTstModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    elif model_type == "TemporalFusionTransformer":
        return TemporalFusionTransformerModel(
            config_dict.get("x_features"),
            config_dict.get("target_feature"),
            config_dict.get("model_params"),
        )

    else:
        raise ValueError(f"Model type '{model_type}' not recognized.")
