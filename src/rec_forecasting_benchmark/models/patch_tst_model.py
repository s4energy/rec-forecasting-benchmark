"""Direct multi step PatchTST style transformer with a projection of the known future covariates.

The PatchTST of `transformers` is not used; this is a plain PyTorch implementation of the core of
the architecture: the target history is cut into overlapping patches, each patch is embedded
linearly, a transformer encoder mixes the patches and a flat linear head emits the whole horizon at once. The
history is instance normalised per window, which is what makes the model robust to level shifts between communities.

PatchTST is channel independent and has no notion of known future inputs. The weather and
calendar features of the horizon, known at prediction time, enter through a separate linear
projection concatenated to the encoder output before the head. Only the target history feeds
the patches, so target derived features are rejected: a lag inside the horizon would leak.
"""

import copy
import logging

import numpy as np
import pandas as pd
import torch
from rec_forecasting_benchmark.models.BaseModel import BaseModel, assert_contiguous_hourly_grid, train_validation_split
from torch import nn

DEFAULT_CONTEXT_LENGTH = 336
DEFAULT_PREDICTION_LENGTH = 72
DEFAULT_PATCH_LENGTH = 16
DEFAULT_PATCH_STRIDE = 8
DEFAULT_MODEL_DIMENSION = 64
DEFAULT_NUMBER_OF_HEADS = 4
DEFAULT_NUMBER_OF_LAYERS = 2
DEFAULT_DROPOUT = 0.1
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_MAX_EPOCHS = 40
DEFAULT_BATCH_SIZE = 64
DEFAULT_EARLY_STOPPING_PATIENCE = 8
DEFAULT_VALIDATION_FRACTION = 0.1
DEFAULT_MINIMUM_TRAINING_SAMPLES = 64
DEFAULT_MINIMUM_CONTEXT_LENGTH = 168
DEFAULT_RANDOM_STATE = 42
DEFAULT_DEVICE = "cuda"
DEFAULT_TIME_COLUMN = "time"
ARM_NAME = "TorchPatchTst"
SCALING_EPSILON = 1e-8

LOGGER = logging.getLogger(f"models.{ARM_NAME}")


class PatchTstNetwork(nn.Module):
    """Patch embedding encoder over the target history, covariate projection, flat linear head"""

    def __init__(
        self,
        context_length: int,
        patch_length: int,
        patch_stride: int,
        number_of_future_features: int,
        prediction_length: int,
        model_dimension: int,
        number_of_heads: int,
        number_of_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.patch_length = patch_length
        self.patch_stride = patch_stride
        number_of_patches = (context_length - patch_length) // patch_stride + 1

        self.patch_embedding = nn.Linear(patch_length, model_dimension)
        self.positional_embedding = nn.Parameter(
            torch.randn(1, number_of_patches, model_dimension) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dimension,
            nhead=number_of_heads,
            dim_feedforward=2 * model_dimension,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=number_of_layers)
        self.future_projection = nn.Linear(
            prediction_length * number_of_future_features, model_dimension
        )
        self.head_dropout = nn.Dropout(dropout)
        self.head = nn.Linear(
            (number_of_patches + 1) * model_dimension, prediction_length
        )

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        """Maps target history `(batch, context)` and future covariates `(batch, horizon, features)` to `(batch, horizon)`."""
        # instance normalisation: each window is scaled by its own mean and standard deviation, and the output back
        window_mean = history.mean(dim=1, keepdim=True)
        window_std = history.std(dim=1, keepdim=True) + SCALING_EPSILON
        patches = ((history - window_mean) / window_std).unfold(
            1, self.patch_length, self.patch_stride
        )
        encoded = self.encoder(self.patch_embedding(patches) + self.positional_embedding)
        future_embedding = self.future_projection(future.flatten(start_dim=1))
        joined = torch.cat([encoded.flatten(start_dim=1), future_embedding], dim=1)
        return self.head(self.head_dropout(joined)) * window_std + window_mean


class TorchPatchTstModel(BaseModel):
    """BaseModel wrapper that keeps the torch specifics out of the forecasting pipeline"""
    requires_contiguous_fit_frame = True


    def __init__(self, features: list[str], target: str, params: dict | None = None):
        super().__init__(list(features or []), target)
        params = dict(params or {})

        self.context_length = int(params.get("context_length", DEFAULT_CONTEXT_LENGTH))
        self.prediction_length = int(params.get("prediction_length", DEFAULT_PREDICTION_LENGTH))
        self.patch_length = int(params.get("patch_length", DEFAULT_PATCH_LENGTH))
        self.patch_stride = int(params.get("patch_stride", DEFAULT_PATCH_STRIDE))
        self.model_dimension = int(params.get("model_dimension", DEFAULT_MODEL_DIMENSION))
        self.number_of_heads = int(params.get("num_heads", DEFAULT_NUMBER_OF_HEADS))
        self.number_of_layers = int(params.get("num_layers", DEFAULT_NUMBER_OF_LAYERS))
        self.dropout = float(params.get("dropout", DEFAULT_DROPOUT))
        self.learning_rate = float(params.get("learning_rate", DEFAULT_LEARNING_RATE))
        self.max_epochs = int(params.get("max_epochs", DEFAULT_MAX_EPOCHS))
        self.batch_size = int(params.get("batch_size", DEFAULT_BATCH_SIZE))
        self.early_stopping_patience = int(
            params.get("early_stopping_patience", DEFAULT_EARLY_STOPPING_PATIENCE)
        )
        self.validation_fraction = float(
            params.get("validation_fraction", DEFAULT_VALIDATION_FRACTION)
        )
        self.minimum_training_samples = int(
            params.get("minimum_training_samples", DEFAULT_MINIMUM_TRAINING_SAMPLES)
        )
        self.minimum_context_length = int(params.get("minimum_context_length",
                                                     DEFAULT_MINIMUM_CONTEXT_LENGTH))
        self.random_state = int(params.get("random_state", DEFAULT_RANDOM_STATE))
        self.time_column = str(params.get("time_column", DEFAULT_TIME_COLUMN))
        self.covariate_columns = [
            feature for feature in self.features if feature != self.time_column
        ]

        requested_device = str(params.get("device", DEFAULT_DEVICE))
        self.device = torch.device(
            requested_device
            if requested_device != "cuda" or torch.cuda.is_available()
            else "cpu"
        )

        target_derived_features = [
            feature for feature in self.features if feature.startswith(f"{target}_")
        ]
        if target_derived_features:
            raise ValueError(
                f"the patch encoder reads the target history itself, target derived "
                f"features would leak inside the horizon: {target_derived_features}"
            )
        if not self.covariate_columns:
            raise ValueError("at least one known future covariate is required")

        self.network: PatchTstNetwork | None = None
        self.feature_means: np.ndarray | None = None
        self.feature_standard_deviations: np.ndarray | None = None
        self.target_mean: float | None = None
        self.target_standard_deviation: float | None = None
        self.number_of_trained_epochs: int | None = None
        self.effective_context_length: int | None = None

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """Trains the network on every window of the training frame, with early stopping on the newest samples.

        Samples are all (target history, future covariates, horizon target) windows at a one-hour stride. Covariates
        and target are standardised with the training statistics; missing values are filled with the training mean.
        The last `validation_fraction` of the samples is the validation block, separated by an embargo of
        `prediction_length` samples (`train_validation_split`); the network of the best validation epoch is kept. The
        context shrinks to what the window supports (`_context_for_window`). The device is the configured one, `cpu`
        when `cuda` is requested but not visible.

        Args:
            x: every hour of the training window (contiguous hourly, checked on `time_column` when present) with the
                covariate columns.
            y: the same rows, column `self.target`.

        Raises:
            ValueError: the frame is not contiguous hourly, or the window is too short for the context floor or for
                `minimum_training_samples`.
        """
        assert_contiguous_hourly_grid(x, self.time_column, ARM_NAME)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.effective_context_length = self._context_for_window(len(x))
        feature_matrix = self._get_feature_matrix(x)
        target_vector = y[self.target].to_numpy(dtype=np.float32)
        self._fit_scaling(feature_matrix, target_vector)
        history, future, horizon_target = self._build_supervised_arrays(
            self._scale_features(feature_matrix), self._scale_target(target_vector)
        )

        train_slice, validation_slice = train_validation_split(
            len(horizon_target), self.validation_fraction, self.prediction_length)
        number_of_validation_samples = validation_slice.stop - validation_slice.start
        number_of_training_samples = train_slice.stop
        train_tensors = [
            torch.from_numpy(array[train_slice])
            for array in (history, future, horizon_target)
        ]
        validation_tensors = [
            torch.from_numpy(array[validation_slice]).to(self.device)
            for array in (history, future, horizon_target)
        ]

        self.network = PatchTstNetwork(
            context_length=self.effective_context_length,
            patch_length=self.patch_length,
            patch_stride=self.patch_stride,
            number_of_future_features=future.shape[2],
            prediction_length=self.prediction_length,
            model_dimension=self.model_dimension,
            number_of_heads=self.number_of_heads,
            number_of_layers=self.number_of_layers,
            dropout=self.dropout,
        ).to(self.device)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
        loss_function = nn.L1Loss()
        best_validation_loss = float("inf")
        best_network_state = copy.deepcopy(self.network.state_dict())
        epochs_without_improvement = 0
        generator = torch.Generator().manual_seed(self.random_state)

        for epoch in range(self.max_epochs):
            self.network.train()
            permutation = torch.randperm(number_of_training_samples, generator=generator)
            for batch_start in range(0, number_of_training_samples, self.batch_size):
                batch_indices = permutation[batch_start : batch_start + self.batch_size]
                history_batch, future_batch, target_batch = [
                    tensor[batch_indices].to(self.device) for tensor in train_tensors
                ]
                optimizer.zero_grad()
                loss = loss_function(self.network(history_batch, future_batch), target_batch)
                loss.backward()
                optimizer.step()

            if number_of_validation_samples == 0:
                continue
            self.network.eval()
            with torch.no_grad():
                validation_loss = loss_function(
                    self.network(*validation_tensors[:2]), validation_tensors[2]
                ).item()
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_network_state = copy.deepcopy(self.network.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.early_stopping_patience:
                    break

        self.number_of_trained_epochs = epoch + 1
        self.network.load_state_dict(best_network_state)
        self.network.eval()

    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Predicts the horizon in one forward pass from the last context of the target history.

        Args:
            steps: horizon length in hourly rows; must equal `prediction_length`.
            x: contiguous hourly history rows followed by the `steps` horizon rows. The patches read the target of the
                last `effective_context_length` history rows, the covariate projection the covariates of the horizon
                rows.

        Returns:
            Array of shape `(steps,)` on the original target scale.

        Raises:
            RuntimeError: `fit` was not called.
            ValueError: `steps` differs from `prediction_length`, or the history is shorter than the context.
        """
        if self.network is None:
            raise RuntimeError("no fitted network available, call `fit` first")
        if steps != self.prediction_length:
            raise ValueError(f"the head emits {self.prediction_length} steps, {steps} requested")
        assert_contiguous_hourly_grid(x, self.time_column, ARM_NAME)

        history_frame = x[:-steps]
        future_frame = x[-steps:]
        self.latest_y_train = history_frame[self.target]
        self.latest_x_train = history_frame[self.features]
        if len(history_frame) < self.effective_context_length:
            raise ValueError(
                f"history of {len(history_frame)} rows is shorter than the "
                f"context_length of {self.effective_context_length}"
            )

        history_sequence = self._scale_target(
            history_frame[self.target].iloc[-self.effective_context_length :].to_numpy(dtype=np.float32)
        )[None, :]
        future_sequence = self._scale_features(self._get_feature_matrix(future_frame))[None]

        with torch.no_grad():
            scaled_prediction = (
                self.network(
                    torch.from_numpy(np.ascontiguousarray(history_sequence)).to(self.device),
                    torch.from_numpy(np.ascontiguousarray(future_sequence)).to(self.device),
                )
                .cpu()
                .numpy()
                .reshape(-1)
            )

        self.latest_prediction = (
            scaled_prediction * self.target_standard_deviation + self.target_mean
        )
        return self.latest_prediction

    def plot_interpretability(self) -> dict:
        """No interpretability output; returns an empty dict"""
        return {}

    def _context_for_window(self, window_rows: int) -> int:
        """The context this window can actually carry.

        A short fit window cannot always feed the configured context: a 336 h window with a 336 h
        context leaves no training sample for a 72 step horizon. Rather than failing every origin of
        such a cell, the context shrinks to what the window supports and the cell records it. Below
        `minimum_context_length` the arm refuses, because a context shorter than a week cannot see
        the weekly cycle and the number would be meaningless.
        """
        affordable = window_rows - self.prediction_length - self.minimum_training_samples + 1
        context = min(self.context_length, affordable)
        # a configuration that asks for less than the floor is honoured; the floor only stops the
        # window from shortening a longer configured context below it
        floor = min(self.minimum_context_length, self.context_length)
        if context < floor:
            raise ValueError(
                f"{ARM_NAME}: a fit window of {window_rows} rows supports a context of at most "
                f"{affordable} h with {self.minimum_training_samples} training samples and a "
                f"{self.prediction_length} h horizon, below the minimum of "
                f"{floor} h")
        if context < self.context_length:
            LOGGER.info("%s: context shortened from %d to %d h for a %d row window",
                        ARM_NAME, self.context_length, context, window_rows)
        return context

    def _get_feature_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        return frame[self.covariate_columns].to_numpy(dtype=np.float32)

    def _fit_scaling(self, feature_matrix: np.ndarray, target_vector: np.ndarray):
        self.feature_means = np.nan_to_num(np.nanmean(feature_matrix, axis=0))
        standard_deviations = np.nanstd(feature_matrix, axis=0)
        self.feature_standard_deviations = np.where(
            np.isfinite(standard_deviations) & (standard_deviations > SCALING_EPSILON),
            standard_deviations,
            1.0,
        )
        self.target_mean = float(np.nanmean(target_vector))
        target_standard_deviation = float(np.nanstd(target_vector))
        self.target_standard_deviation = (
            target_standard_deviation if target_standard_deviation > SCALING_EPSILON else 1.0
        )

    def _scale_features(self, feature_matrix: np.ndarray) -> np.ndarray:
        filled_matrix = np.where(np.isfinite(feature_matrix), feature_matrix, self.feature_means)
        return ((filled_matrix - self.feature_means) / self.feature_standard_deviations).astype(
            np.float32
        )

    def _scale_target(self, target_vector: np.ndarray) -> np.ndarray:
        filled_vector = np.where(np.isfinite(target_vector), target_vector, self.target_mean)
        return ((filled_vector - self.target_mean) / self.target_standard_deviation).astype(
            np.float32
        )

    def _build_supervised_arrays(
        self, scaled_features: np.ndarray, scaled_target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cuts the train window into (target history, future exogenous, horizon target) samples"""
        number_of_samples = len(scaled_target) - self.effective_context_length - self.prediction_length + 1
        if number_of_samples < self.minimum_training_samples:
            raise ValueError(
                f"train window of {len(scaled_target)} rows yields only {number_of_samples} "
                f"training samples, minimum is {self.minimum_training_samples}"
            )
        horizon_slice = slice(self.effective_context_length, self.effective_context_length + number_of_samples)
        history_windows = np.lib.stride_tricks.sliding_window_view(
            scaled_target, window_shape=self.effective_context_length
        )[:number_of_samples]
        future_windows = np.lib.stride_tricks.sliding_window_view(
            scaled_features, window_shape=self.prediction_length, axis=0
        ).transpose(0, 2, 1)[horizon_slice]
        target_windows = np.lib.stride_tricks.sliding_window_view(
            scaled_target, window_shape=self.prediction_length
        )[horizon_slice]
        return tuple(
            np.ascontiguousarray(windows)
            for windows in (history_windows, future_windows, target_windows)
        )
