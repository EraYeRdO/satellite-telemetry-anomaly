"""LSTM forecaster: read the last l_s steps, predict the next n_pred telemetry values."""

from __future__ import annotations

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    """Stacked LSTM followed by a linear head (Telemanom defaults: 2 x 80, dropout 0.3)."""

    def __init__(
        self,
        n_features: int,
        hidden: int = 80,
        layers: int = 2,
        dropout: float = 0.3,
        n_pred: int = 10,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden, n_pred)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, l_s, n_features) -> (batch, n_pred)."""
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])
