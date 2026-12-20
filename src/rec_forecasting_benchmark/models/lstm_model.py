"""Sequence to sequence LSTM model for multivariate multi step ahead energy forecasting.

The model is trained on a window of measured history and predicts the whole forecast horizon
in one forward pass. It therefore never consumes its own predictions, which removes the error
accumulation of the recursive tree based path in `rec_forecasting_benchmark.modeling.predict_timeinterval`.

The encoder reads the last `sequence_length` hours of exogenous features together with the
measured target. The decoder reads the exogenous features of the forecast horizon, which are
known at prediction time (weather forecast and calendar), and emits one value per hour.

Target derived features (lags, rolling statistics) are deliberately not part of the feature
set of this model: the encoder already receives the measured target as its own channel, and
the splitter blanks target derived columns inside the test window.
"""

import copy
import logging
import math

import numpy as np
import pandas as pd
import torch
from rec_forecasting_benchmark.models.BaseModel import BaseModel, assert_contiguous_hourly_grid, train_validation_split
from torch import nn

DEFAULT_SEQUENCE_LENGTH = 168
DEFAULT_PREDICTION_LENGTH = 72
DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_LAYERS = 2
DEFAULT_DROPOUT = 0.1
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_WEIGHT_DECAY = 0.0
DEFAULT_MAX_EPOCHS = 60
DEFAULT_BATCH_SIZE = 128
DEFAULT_EARLY_STOPPING_PATIENCE = 8
DEFAULT_VALIDATION_FRACTION = 0.1
DEFAULT_MINIMUM_TRAINING_SAMPLES = 64
DEFAULT_MINIMUM_SEQUENCE_LENGTH = 168
DEFAULT_RANDOM_STATE = 42
DEFAULT_DEVICE = "cuda"
DEFAULT_TIME_COLUMN = "time"
ARM_NAME = "LSTM"
LOGGER = logging.getLogger(f"models.{ARM_NAME}")
SCALING_EPSILON = 1e-8


class EncoderDecoderLSTM(nn.Module):
    """Encoder over measured history, decoder over the known exogenous features of the horizon"""

    def __init__(
        self,
        number_of_history_features: int,
        number_of_future_features: int,
        hidden_size: int,
        number_of_layers: int,
        dropout: float,
    ):
        super().__init__()
        recurrent_dropout = dropout if number_of_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=number_of_history_features,
            hidden_size=hidden_size,
            num_layers=number_of_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.decoder = nn.LSTM(
            input_size=number_of_future_features,
            hidden_size=hidden_size,
            num_layers=number_of_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(
        self, history_sequence: torch.Tensor, future_sequence: torch.Tensor
    ) -> torch.Tensor:
        """Maps history `(batch, sequence, features + 1)` and future `(batch, horizon, features)` to `(batch, horizon)`."""
        _, encoder_state = self.encoder(history_sequence)
        decoder_output, _ = self.decoder(future_sequence, encoder_state)
        return self.output_layer(decoder_output).squeeze(-1)


class LSTMModel(BaseModel):
    """BaseModel wrapper that keeps the torch specifics out of the forecasting pipeline"""
    requires_contiguous_fit_frame = True


    def __init__(self, features: list[str], target: str, params: dict):
        super().__init__(features, target)
        params = dict(params or {})

        self.sequence_length = int(params.get("sequence_length", DEFAULT_SEQUENCE_LENGTH))
        self.effective_sequence_length: int | None = None
        self.prediction_length = int(
            params.get("prediction_length", DEFAULT_PREDICTION_LENGTH)
        )
        self.hidden_size = int(params.get("hidden_size", DEFAULT_HIDDEN_SIZE))
        self.number_of_layers = int(params.get("num_layers", DEFAULT_NUM_LAYERS))
        self.dropout = float(params.get("dropout", DEFAULT_DROPOUT))
        self.learning_rate = float(params.get("learning_rate", DEFAULT_LEARNING_RATE))
        self.weight_decay = float(params.get("weight_decay", DEFAULT_WEIGHT_DECAY))
        self.max_epochs = int(params.get("max_epochs", DEFAULT_MAX_EPOCHS))
        self.batch_size = int(params.get("batch_size", DEFAULT_BATCH_SIZE))
        self.early_stopping_patience = int(
            params.get("early_stopping_patience", DEFAULT_EARLY_STOPPING_PATIENCE)
        )
        self.validation_fraction = float(
            params.get("validation_fraction", DEFAULT_VALIDATION_FRACTION)
        )
        self.minimum_sequence_length = int(
            params.get("minimum_sequence_length", DEFAULT_MINIMUM_SEQUENCE_LENGTH))
        self.minimum_training_samples = int(
            params.get("minimum_training_samples", DEFAULT_MINIMUM_TRAINING_SAMPLES)
        )
        self.random_state = int(params.get("random_state", DEFAULT_RANDOM_STATE))
        self.time_column = str(params.get("time_column", DEFAULT_TIME_COLUMN))
        self.covariate_columns = [
            feature for feature in features if feature != self.time_column
        ]

        requested_device = str(params.get("device", DEFAULT_DEVICE))
        self.device = torch.device(
            requested_device
            if requested_device != "cuda" or torch.cuda.is_available()
            else "cpu"
        )

        self.network: EncoderDecoderLSTM | None = None
        self.feature_means: np.ndarray | None = None
        self.feature_standard_deviations: np.ndarray | None = None
        self.target_mean: float | None = None
        self.target_standard_deviation: float | None = None
        self.number_of_trained_epochs: int | None = None
        self.best_validation_epoch: int | None = None
        self.number_of_nonfinite_validation_epochs: int = 0
        self.stopped_by_patience: bool = False

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """Trains the encoder-decoder on every window of the training frame, with early stopping on the newest samples.

        Samples are all (history, horizon) windows at a one-hour stride. Features and target are standardised with
        the training statistics; missing values are filled with the training mean before scaling. The last
        `validation_fraction` of the samples is the validation block, separated from the training block by an
        embargo of `prediction_length` samples (`train_validation_split`); the network of the best validation epoch
        is kept. The device is the configured one, `cpu` when `cuda` is requested but not visible.

        Args:
            x: every hour of the training window (contiguous hourly, checked on `time_column` when present) with the
                covariate columns.
            y: the same rows, column `self.target`.

        Raises:
            ValueError: the frame is not contiguous hourly, the window is too short for the encoder floor or for
                `minimum_training_samples`.
        """
        self.effective_sequence_length = self._sequence_for_window(len(x))
        assert_contiguous_hourly_grid(x, self.time_column, ARM_NAME)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        feature_matrix = self._get_feature_matrix(x)
        target_vector = y[self.target].to_numpy(dtype=np.float32)

        self._fit_scaling(feature_matrix, target_vector)
        scaled_features = self._scale_features(feature_matrix)
        scaled_target = self._scale_target(target_vector)

        history, future, horizon_target = self._build_supervised_arrays(
            scaled_features, scaled_target
        )

        train_slice, validation_slice = train_validation_split(
            len(horizon_target), self.validation_fraction, self.prediction_length)
        number_of_validation_samples = validation_slice.stop - validation_slice.start
        number_of_training_samples = train_slice.stop

        history_train = torch.from_numpy(history[train_slice])
        future_train = torch.from_numpy(future[train_slice])
        target_train = torch.from_numpy(horizon_target[train_slice])

        has_validation_set = number_of_validation_samples > 0
        if has_validation_set:
            history_validation = torch.from_numpy(
                history[validation_slice]
            ).to(self.device)
            future_validation = torch.from_numpy(
                future[validation_slice]
            ).to(self.device)
            target_validation = torch.from_numpy(
                horizon_target[validation_slice]
            ).to(self.device)

        self.network = EncoderDecoderLSTM(
            number_of_history_features=history.shape[2],
            number_of_future_features=future.shape[2],
            hidden_size=self.hidden_size,
            number_of_layers=self.number_of_layers,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        loss_function = nn.L1Loss()
        validation_loss_function = nn.L1Loss()

        best_validation_loss = float("inf")
        best_network_state = copy.deepcopy(self.network.state_dict())
        epochs_without_improvement = 0
        self.best_validation_epoch = None
        self.number_of_nonfinite_validation_epochs = 0
        self.stopped_by_patience = False
        generator = torch.Generator().manual_seed(self.random_state)

        for epoch in range(self.max_epochs):
            self.network.train()
            permutation = torch.randperm(number_of_training_samples, generator=generator)

            for batch_start in range(0, number_of_training_samples, self.batch_size):
                batch_indices = permutation[batch_start : batch_start + self.batch_size]
                optimizer.zero_grad()
                batch_prediction = self.network(
                    history_train[batch_indices].to(self.device),
                    future_train[batch_indices].to(self.device),
                )
                loss = loss_function(
                    batch_prediction, target_train[batch_indices].to(self.device)
                )
                loss.backward()
                optimizer.step()

            if not has_validation_set:
                continue

            self.network.eval()
            with torch.no_grad():
                validation_loss = validation_loss_function(
                    self.network(history_validation, future_validation),
                    target_validation,
                ).item()
            if not math.isfinite(validation_loss):
                self.number_of_nonfinite_validation_epochs += 1

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_network_state = copy.deepcopy(self.network.state_dict())
                epochs_without_improvement = 0
                self.best_validation_epoch = epoch + 1
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.early_stopping_patience:
                    self.stopped_by_patience = True
                    break

        self.number_of_trained_epochs = epoch + 1
        self.network.load_state_dict(best_network_state)
        self.network.eval()

    def predict(self, steps: int, x: pd.DataFrame) -> np.ndarray:
        """Predicts the horizon in one forward pass from the last encoder window of the history.

        Args:
            steps: horizon length in hourly rows; equal to `prediction_length` in the benchmark.
            x: contiguous hourly history rows followed by the `steps` horizon rows. The encoder reads the covariates
                and the target of the last `effective_sequence_length` history rows, the decoder the covariates of the
                horizon rows.

        Returns:
            Array of shape `(steps,)` on the original target scale.

        Raises:
            RuntimeError: `fit` was not called.
            ValueError: the history is shorter than the encoder window.
        """
        if self.network is None:
            raise RuntimeError("no fitted network available, call `fit` first")
        assert_contiguous_hourly_grid(x, self.time_column, ARM_NAME)

        history_frame = x[:-steps]
        future_frame = x[-steps:]

        self.latest_y_train = history_frame[self.target]
        self.latest_x_train = history_frame[self.features]

        if len(history_frame) < self.effective_sequence_length:
            raise ValueError(
                f"history of {len(history_frame)} rows is shorter than the "
                f"sequence_length of {self.effective_sequence_length}"
            )

        history_window = history_frame.iloc[-self.effective_sequence_length :]
        scaled_history_features = self._scale_features(
            self._get_feature_matrix(history_window)
        )
        scaled_history_target = self._scale_target(
            history_window[self.target].to_numpy(dtype=np.float32)
        )
        history_sequence = np.concatenate(
            [scaled_history_features, scaled_history_target[:, None]], axis=1
        )[None, :, :]

        future_sequence = self._scale_features(self._get_feature_matrix(future_frame))[
            None, :, :
        ]

        with torch.no_grad():
            scaled_prediction = (
                self.network(
                    torch.from_numpy(np.ascontiguousarray(history_sequence)).to(
                        self.device
                    ),
                    torch.from_numpy(np.ascontiguousarray(future_sequence)).to(
                        self.device
                    ),
                )
                .cpu()
                .numpy()
                .reshape(-1)
            )

        self.latest_prediction = self._inverse_scale_target(scaled_prediction)
        return self.latest_prediction

    def plot_interpretability(self) -> dict:
        """Gradient based attributions are not implemented; returns an empty dict"""
        return {}

    def _sequence_for_window(self, window_rows: int) -> int:
        """The encoder length this window supports; see the same rule in `patch_tst_model`.

        A short fit window cannot always carry the configured encoder, the 72 h horizon and
        `minimum_training_samples` samples at once. The encoder shrinks to what fits rather than letting
        the arm fail every origin (each recorded failed, without a prediction), and refuses below
        `minimum_sequence_length`.
        """
        affordable = window_rows - self.prediction_length - self.minimum_training_samples + 1
        sequence = min(self.sequence_length, affordable)
        # a configuration that asks for less than the floor is honoured; the floor only stops the
        # window from shortening a longer configured encoder below it
        floor = min(self.minimum_sequence_length, self.sequence_length)
        if sequence < floor:
            raise ValueError(
                f"{ARM_NAME}: a fit window of {window_rows} rows supports an encoder of at most "
                f"{affordable} h with {self.minimum_training_samples} training samples and a "
                f"{self.prediction_length} h horizon, below the minimum of "
                f"{floor} h")
        if sequence < self.sequence_length:
            LOGGER.info("%s: encoder shortened from %d to %d h for a %d row window",
                        ARM_NAME, self.sequence_length, sequence, window_rows)
        return sequence

    def _get_feature_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        return frame[self.covariate_columns].to_numpy(dtype=np.float32)

    def _fit_scaling(self, feature_matrix: np.ndarray, target_vector: np.ndarray):
        self.feature_means = np.nanmean(feature_matrix, axis=0)
        self.feature_standard_deviations = np.nanstd(feature_matrix, axis=0)
        self.feature_means = np.nan_to_num(self.feature_means)
        self.feature_standard_deviations = np.where(
            np.isfinite(self.feature_standard_deviations)
            & (self.feature_standard_deviations > SCALING_EPSILON),
            self.feature_standard_deviations,
            1.0,
        )
        self.target_mean = float(np.nanmean(target_vector))
        target_standard_deviation = float(np.nanstd(target_vector))
        self.target_standard_deviation = (
            target_standard_deviation
            if target_standard_deviation > SCALING_EPSILON
            else 1.0
        )

    def _scale_features(self, feature_matrix: np.ndarray) -> np.ndarray:
        filled_matrix = np.where(
            np.isfinite(feature_matrix), feature_matrix, self.feature_means
        )
        return (
            (filled_matrix - self.feature_means) / self.feature_standard_deviations
        ).astype(np.float32)

    def _scale_target(self, target_vector: np.ndarray) -> np.ndarray:
        filled_vector = np.where(
            np.isfinite(target_vector), target_vector, self.target_mean
        )
        return (
            (filled_vector - self.target_mean) / self.target_standard_deviation
        ).astype(np.float32)

    def _inverse_scale_target(self, scaled_target: np.ndarray) -> np.ndarray:
        return scaled_target * self.target_standard_deviation + self.target_mean

    def _build_supervised_arrays(
        self, scaled_features: np.ndarray, scaled_target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cuts the train window into (history, future exogenous, horizon target) samples"""
        number_of_rows = len(scaled_target)
        number_of_samples = (
            number_of_rows - self.effective_sequence_length - self.prediction_length + 1
        )
        if number_of_samples < self.minimum_training_samples:
            raise ValueError(
                f"train window of {number_of_rows} rows yields only {number_of_samples} "
                f"training samples, minimum is {self.minimum_training_samples}"
            )

        history_source = np.concatenate(
            [scaled_features, scaled_target[:, None]], axis=1
        )
        history_windows = np.lib.stride_tricks.sliding_window_view(
            history_source, window_shape=self.effective_sequence_length, axis=0
        ).transpose(0, 2, 1)[:number_of_samples]

        future_windows = np.lib.stride_tricks.sliding_window_view(
            scaled_features, window_shape=self.prediction_length, axis=0
        ).transpose(0, 2, 1)[self.effective_sequence_length : self.effective_sequence_length + number_of_samples]

        target_windows = np.lib.stride_tricks.sliding_window_view(
            scaled_target, window_shape=self.prediction_length
        )[self.effective_sequence_length : self.effective_sequence_length + number_of_samples]

        return (
            np.ascontiguousarray(history_windows),
            np.ascontiguousarray(future_windows),
            np.ascontiguousarray(target_windows),
        )
