"""Temporal Fusion Transformer over the target history and the known future covariates.

A plain PyTorch implementation of the components the TFT paper specifies (Lim, Arik, Loeff, Pfister 2021,
*Temporal Fusion Transformers for interpretable multi-horizon time series forecasting*, IJF 37(4)), against the
same `BaseModel` interface as every other direct arm:

- gated residual networks as the single nonlinear building block, each one gated and skipped so
  an unused branch can be switched off rather than having to learn the identity;
- variable selection networks over past and future inputs separately, which give the per variable
  weights this arm is read for;
- an LSTM encoder over the history and an LSTM decoder over the horizon for local processing,
  wrapped in a gated skip connection;
- interpretable multi head attention - one shared value projection across heads, heads averaged -
  masked so no position attends to a later one;
- a position wise feed forward block and a linear head that emits one value per horizon step.

Left out: static covariates (a single-community run has none, so the four static context vectors of the TFT paper
would be constants) and the quantile head (the arm is fitted to a point forecast under MAE, like the other neural
arms). The variable selection weights are returned by `plot_interpretability`.

Level robustness comes from instance normalising the target inside the network, as in
`patch_tst_model`: the horizon is emitted in units of the window's own mean and standard deviation
and mapped back afterwards, so a community's absolute size never reaches the weights.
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
DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUMBER_OF_HEADS = 4
DEFAULT_NUMBER_OF_LSTM_LAYERS = 1
DEFAULT_DROPOUT = 0.1
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_MAX_EPOCHS = 40
DEFAULT_BATCH_SIZE = 64
DEFAULT_EARLY_STOPPING_PATIENCE = 8
DEFAULT_VALIDATION_FRACTION = 0.1
DEFAULT_MINIMUM_TRAINING_SAMPLES = 64
DEFAULT_MINIMUM_CONTEXT_LENGTH = 168
DEFAULT_GRADIENT_CLIP_NORM = 1.0
DEFAULT_RANDOM_STATE = 42
DEFAULT_DEVICE = "cuda"
DEFAULT_TIME_COLUMN = "time"
ARM_NAME = "TemporalFusionTransformer"
SCALING_EPSILON = 1e-8

LOGGER = logging.getLogger(f"models.{ARM_NAME}")


class GatedLinearUnit(nn.Module):
    """The TFT paper's gating: one projection carries the signal, a second decides how much passes"""

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.signal = nn.Linear(input_size, output_size)
        self.gate = nn.Linear(input_size, output_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Returns the signal projection times the sigmoid gate, on the last dimension of `inputs`."""
        return self.signal(inputs) * torch.sigmoid(self.gate(inputs))


class GateAddNorm(nn.Module):
    """Gated skip connection: dropout, gate, add the residual, normalise"""

    def __init__(self, input_size: int, output_size: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.gate = GatedLinearUnit(input_size, output_size)
        self.norm = nn.LayerNorm(output_size)

    def forward(self, inputs: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """Returns `LayerNorm(gate(dropout(inputs)) + residual)`."""
        return self.norm(self.gate(self.dropout(inputs)) + residual)


class GatedResidualNetwork(nn.Module):
    """ELU layer, linear layer, gated skip. The only nonlinearity the architecture uses."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int, dropout: float):
        super().__init__()
        self.projection = (nn.Linear(input_size, output_size)
                           if input_size != output_size else None)
        self.first = nn.Linear(input_size, hidden_size)
        self.second = nn.Linear(hidden_size, hidden_size)
        self.gate_add_norm = GateAddNorm(hidden_size, output_size, dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Applies the ELU and linear layers and the gated skip to the last dimension of `inputs`."""
        residual = inputs if self.projection is None else self.projection(inputs)
        hidden = self.second(nn.functional.elu(self.first(inputs)))
        return self.gate_add_norm(hidden, residual)


class VariableSelectionNetwork(nn.Module):
    """Per variable transformation plus softmax weights over the variables, shared across time.

    The weights are what makes the arm interpretable: one number per input variable per time step,
    saying how much of the representation it contributed.
    """

    def __init__(self, number_of_variables: int, hidden_size: int, dropout: float):
        super().__init__()
        self.number_of_variables = number_of_variables
        self.variable_grns = nn.ModuleList(
            [GatedResidualNetwork(1, hidden_size, hidden_size, dropout)
             for _ in range(number_of_variables)])
        self.weight_grn = GatedResidualNetwork(number_of_variables, hidden_size,
                                               number_of_variables, dropout)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Maps `(batch, time, variables)` to the weighted embedding `(batch, time, hidden)` and the variable weights
        `(batch, time, variables)`."""
        # inputs: (batch, time, variables)
        weights = torch.softmax(self.weight_grn(inputs), dim=-1).unsqueeze(-1)
        transformed = torch.stack(
            [grn(inputs[..., position : position + 1])
             for position, grn in enumerate(self.variable_grns)], dim=-2)
        return (transformed * weights).sum(dim=-2), weights.squeeze(-1)


class InterpretableMultiHeadAttention(nn.Module):
    """Multi head attention with one value projection shared by every head, heads averaged.

    Sharing the values is the TFT paper's change to the standard block: the attention weights of the
    heads can then be averaged into one interpretable matrix, because they all weight the same
    representation.
    """

    def __init__(self, hidden_size: int, number_of_heads: int, dropout: float):
        super().__init__()
        if hidden_size % number_of_heads:
            raise ValueError(f"hidden_size {hidden_size} is not divisible by num_heads {number_of_heads}")
        self.number_of_heads = number_of_heads
        self.head_size = hidden_size // number_of_heads
        self.queries = nn.Linear(hidden_size, hidden_size)
        self.keys = nn.Linear(hidden_size, hidden_size)
        self.values = nn.Linear(hidden_size, self.head_size)
        self.output = nn.Linear(self.head_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the attended output `(batch, queries, hidden)` and the head-averaged weights `(batch, queries, keys)`;
        positions where `mask` is True are not attended to."""
        batch, query_length, _ = queries.shape
        key_length = keys.shape[1]
        query_heads = self.queries(queries).view(batch, query_length, self.number_of_heads,
                                                 self.head_size).transpose(1, 2)
        key_heads = self.keys(keys).view(batch, key_length, self.number_of_heads,
                                         self.head_size).transpose(1, 2)
        shared_values = self.values(values).unsqueeze(1)

        scores = query_heads @ key_heads.transpose(-2, -1) / self.head_size**0.5
        scores = scores.masked_fill(mask, float("-inf"))
        attention = self.dropout(torch.softmax(scores, dim=-1))
        head_outputs = attention @ shared_values
        return self.output(head_outputs.mean(dim=1)), attention.mean(dim=1)


class TemporalFusionTransformerNetwork(nn.Module):
    """Encoder over the history, decoder over the horizon, attention across both"""

    def __init__(self, number_of_past_variables: int, number_of_future_variables: int,
                 context_length: int, prediction_length: int, hidden_size: int,
                 number_of_heads: int, number_of_lstm_layers: int, dropout: float):
        super().__init__()
        self.context_length = context_length
        self.prediction_length = prediction_length

        self.past_selection = VariableSelectionNetwork(number_of_past_variables, hidden_size, dropout)
        self.future_selection = VariableSelectionNetwork(number_of_future_variables, hidden_size, dropout)
        self.encoder = nn.LSTM(hidden_size, hidden_size, num_layers=number_of_lstm_layers,
                               dropout=dropout if number_of_lstm_layers > 1 else 0.0, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, num_layers=number_of_lstm_layers,
                               dropout=dropout if number_of_lstm_layers > 1 else 0.0, batch_first=True)
        self.post_lstm = GateAddNorm(hidden_size, hidden_size, dropout)
        self.enrichment = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
        self.attention = InterpretableMultiHeadAttention(hidden_size, number_of_heads, dropout)
        self.post_attention = GateAddNorm(hidden_size, hidden_size, dropout)
        self.feed_forward = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
        self.post_feed_forward = GateAddNorm(hidden_size, hidden_size, dropout)
        self.head = nn.Linear(hidden_size, 1)

        total_length = context_length + prediction_length
        causal = torch.triu(torch.ones(total_length, total_length, dtype=torch.bool), diagonal=1)
        self.register_buffer("attention_mask", causal[context_length:].unsqueeze(0), persistent=False)

    def forward(self, history_target: torch.Tensor, history_covariates: torch.Tensor,
                future_covariates: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Forecasts the horizon from target history `(batch, context)`, past covariates `(batch, context, features)`
        and future covariates `(batch, horizon, features)`.

        Returns:
            The prediction `(batch, horizon)` on the scale of `history_target`, and a dict of the past and future
            variable selection weights and the attention weights (detached).
        """
        # instance normalisation of the target history; the prediction is mapped back at the end
        window_mean = history_target.mean(dim=1, keepdim=True)
        window_std = history_target.std(dim=1, keepdim=True) + SCALING_EPSILON
        normalised_target = ((history_target - window_mean) / window_std).unsqueeze(-1)

        past_inputs = torch.cat([normalised_target, history_covariates], dim=-1)
        past_embedding, past_weights = self.past_selection(past_inputs)
        future_embedding, future_weights = self.future_selection(future_covariates)

        encoded, state = self.encoder(past_embedding)
        decoded, _ = self.decoder(future_embedding, state)
        temporal = torch.cat([
            self.post_lstm(encoded, past_embedding),
            self.post_lstm(decoded, future_embedding),
        ], dim=1)

        enriched = self.enrichment(temporal)
        attended, attention_weights = self.attention(
            enriched[:, self.context_length:], enriched, enriched, self.attention_mask)
        gated = self.post_attention(attended, enriched[:, self.context_length:])
        output = self.post_feed_forward(self.feed_forward(gated), temporal[:, self.context_length:])

        prediction = self.head(output).squeeze(-1) * window_std + window_mean
        return prediction, {"past_variable_weights": past_weights.detach(),
                            "future_variable_weights": future_weights.detach(),
                            "attention_weights": attention_weights.detach()}


class TemporalFusionTransformerModel(BaseModel):
    """BaseModel wrapper, same contract as the other direct arms: fit on a window, predict 72 steps"""
    requires_contiguous_fit_frame = True


    def __init__(self, features: list[str], target: str, params: dict | None = None):
        super().__init__(list(features or []), target)
        params = dict(params or {})

        self.context_length = int(params.get("context_length", DEFAULT_CONTEXT_LENGTH))
        self.prediction_length = int(params.get("prediction_length", DEFAULT_PREDICTION_LENGTH))
        self.hidden_size = int(params.get("hidden_size", params.get("model_dimension", DEFAULT_HIDDEN_SIZE)))
        self.number_of_heads = int(params.get("num_heads", DEFAULT_NUMBER_OF_HEADS))
        self.number_of_lstm_layers = int(params.get("num_layers", DEFAULT_NUMBER_OF_LSTM_LAYERS))
        self.dropout = float(params.get("dropout", DEFAULT_DROPOUT))
        self.learning_rate = float(params.get("learning_rate", DEFAULT_LEARNING_RATE))
        self.max_epochs = int(params.get("max_epochs", DEFAULT_MAX_EPOCHS))
        self.batch_size = int(params.get("batch_size", DEFAULT_BATCH_SIZE))
        self.early_stopping_patience = int(params.get("early_stopping_patience",
                                                      DEFAULT_EARLY_STOPPING_PATIENCE))
        self.validation_fraction = float(params.get("validation_fraction", DEFAULT_VALIDATION_FRACTION))
        self.minimum_training_samples = int(params.get("minimum_training_samples",
                                                       DEFAULT_MINIMUM_TRAINING_SAMPLES))
        self.gradient_clip_norm = float(params.get("gradient_clip_norm", DEFAULT_GRADIENT_CLIP_NORM))
        self.minimum_context_length = int(params.get("minimum_context_length",
                                                     DEFAULT_MINIMUM_CONTEXT_LENGTH))
        self.random_state = int(params.get("random_state", DEFAULT_RANDOM_STATE))
        self.time_column = str(params.get("time_column", DEFAULT_TIME_COLUMN))
        self.covariate_columns = [feature for feature in self.features if feature != self.time_column]

        requested_device = str(params.get("device", DEFAULT_DEVICE))
        self.device = torch.device(requested_device
                                   if requested_device != "cuda" or torch.cuda.is_available() else "cpu")

        target_derived_features = [feature for feature in self.features
                                   if feature.startswith(f"{target}_")]
        if target_derived_features:
            raise ValueError(f"the encoder reads the target history itself, target derived features "
                             f"would leak inside the horizon: {target_derived_features}")
        if not self.covariate_columns:
            raise ValueError("at least one known future covariate is required")

        self.network: TemporalFusionTransformerNetwork | None = None
        self.feature_means: np.ndarray | None = None
        self.feature_standard_deviations: np.ndarray | None = None
        self.target_mean: float | None = None
        self.target_standard_deviation: float | None = None
        self.number_of_trained_epochs: int | None = None
        self.effective_context_length: int | None = None
        self.latest_interpretation: dict | None = None

    def fit(self, x: pd.DataFrame, y: pd.DataFrame):
        """Trains the network on every window of the training frame, with early stopping on the newest samples.

        Samples are all (target history, past covariates, future covariates, horizon target) windows at a one-hour
        stride, standardised with the training statistics (missing values filled with the training mean). The last
        `validation_fraction` of the samples is the validation block, separated by an embargo of `prediction_length`
        samples (`train_validation_split`); gradients are clipped to `gradient_clip_norm`; the network of the best
        validation epoch is kept. The device is the configured one, `cpu` when `cuda` is requested but not visible.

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
        samples = self._build_supervised_arrays(self._scale_features(feature_matrix),
                                                self._scale_target(target_vector))
        history_target, history_covariates, future_covariates, horizon_target = samples

        train_slice, validation_slice = train_validation_split(
            len(horizon_target), self.validation_fraction, self.prediction_length)
        number_of_validation_samples = validation_slice.stop - validation_slice.start
        number_of_training_samples = train_slice.stop
        train_tensors = [torch.from_numpy(array[train_slice]) for array in samples]
        validation_tensors = [torch.from_numpy(array[validation_slice]).to(self.device)
                              for array in samples]

        self.network = TemporalFusionTransformerNetwork(
            number_of_past_variables=1 + history_covariates.shape[2],
            number_of_future_variables=future_covariates.shape[2],
            context_length=self.effective_context_length,
            prediction_length=self.prediction_length,
            hidden_size=self.hidden_size,
            number_of_heads=self.number_of_heads,
            number_of_lstm_layers=self.number_of_lstm_layers,
            dropout=self.dropout,
        ).to(self.device)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
        loss_function = nn.L1Loss()
        best_validation_loss = float("inf")
        best_network_state = copy.deepcopy(self.network.state_dict())
        epochs_without_improvement = 0
        generator = torch.Generator().manual_seed(self.random_state)
        epoch = -1

        for epoch in range(self.max_epochs):
            self.network.train()
            permutation = torch.randperm(number_of_training_samples, generator=generator)
            for batch_start in range(0, number_of_training_samples, self.batch_size):
                batch_indices = permutation[batch_start : batch_start + self.batch_size]
                batch = [tensor[batch_indices].to(self.device) for tensor in train_tensors]
                optimizer.zero_grad()
                prediction, _ = self.network(*batch[:3])
                loss = loss_function(prediction, batch[3])
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.gradient_clip_norm)
                optimizer.step()

            if number_of_validation_samples == 0:
                continue
            self.network.eval()
            with torch.no_grad():
                prediction, _ = self.network(*validation_tensors[:3])
                validation_loss = loss_function(prediction, validation_tensors[3]).item()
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
        """Predicts the horizon in one forward pass and keeps the interpretation weights in `latest_interpretation`.

        Args:
            steps: horizon length in hourly rows; must equal `prediction_length`.
            x: contiguous hourly history rows followed by the `steps` horizon rows; the last `effective_context_length`
                history rows give the target and past covariates, the horizon rows the future covariates.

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
            raise ValueError(f"history of {len(history_frame)} rows is shorter than the "
                             f"context_length of {self.effective_context_length}")

        history_target = self._scale_target(
            history_frame[self.target].iloc[-self.effective_context_length :].to_numpy(dtype=np.float32))[None, :]
        history_covariates = self._scale_features(
            self._get_feature_matrix(history_frame.iloc[-self.effective_context_length :]))[None]
        future_covariates = self._scale_features(self._get_feature_matrix(future_frame))[None]

        with torch.no_grad():
            prediction, interpretation = self.network(
                *[torch.from_numpy(np.ascontiguousarray(array)).to(self.device)
                  for array in (history_target, history_covariates, future_covariates)])
        self.latest_interpretation = {name: tensor.cpu().numpy()
                                      for name, tensor in interpretation.items()}
        self.latest_prediction = (prediction.cpu().numpy().reshape(-1)
                                  * self.target_standard_deviation + self.target_mean)
        return self.latest_prediction

    def plot_interpretability(self) -> dict:
        """Mean variable selection weight per input, and the mean attention over the history"""
        if not self.latest_interpretation:
            return {}
        past = self.latest_interpretation["past_variable_weights"][0].mean(axis=0)
        future = self.latest_interpretation["future_variable_weights"][0].mean(axis=0)
        return {
            "past_variable_weights": dict(zip([self.target, *self.covariate_columns], past.tolist())),
            "future_variable_weights": dict(zip(self.covariate_columns, future.tolist())),
            "attention_weights": self.latest_interpretation["attention_weights"][0].mean(axis=0).tolist(),
        }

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
            standard_deviations, 1.0)
        self.target_mean = float(np.nanmean(target_vector))
        target_standard_deviation = float(np.nanstd(target_vector))
        self.target_standard_deviation = (target_standard_deviation
                                          if target_standard_deviation > SCALING_EPSILON else 1.0)

    def _scale_features(self, feature_matrix: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(feature_matrix), feature_matrix, self.feature_means)
        return ((filled - self.feature_means) / self.feature_standard_deviations).astype(np.float32)

    def _scale_target(self, target_vector: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(target_vector), target_vector, self.target_mean)
        return ((filled - self.target_mean) / self.target_standard_deviation).astype(np.float32)

    def _build_supervised_arrays(self, scaled_features: np.ndarray, scaled_target: np.ndarray):
        """Cuts the window into (target history, past covariates, future covariates, horizon target)"""
        number_of_samples = len(scaled_target) - self.effective_context_length - self.prediction_length + 1
        if number_of_samples < self.minimum_training_samples:
            raise ValueError(f"train window of {len(scaled_target)} rows yields only "
                             f"{number_of_samples} training samples, minimum is "
                             f"{self.minimum_training_samples}")
        horizon_slice = slice(self.effective_context_length, self.effective_context_length + number_of_samples)
        history_target = np.lib.stride_tricks.sliding_window_view(
            scaled_target, window_shape=self.effective_context_length)[:number_of_samples]
        history_covariates = np.lib.stride_tricks.sliding_window_view(
            scaled_features, window_shape=self.effective_context_length, axis=0
        ).transpose(0, 2, 1)[:number_of_samples]
        future_covariates = np.lib.stride_tricks.sliding_window_view(
            scaled_features, window_shape=self.prediction_length, axis=0
        ).transpose(0, 2, 1)[horizon_slice]
        horizon_target = np.lib.stride_tricks.sliding_window_view(
            scaled_target, window_shape=self.prediction_length)[horizon_slice]
        return tuple(np.ascontiguousarray(windows) for windows in
                     (history_target, history_covariates, future_covariates, horizon_target))
