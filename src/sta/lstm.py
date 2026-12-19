"""LSTM forecaster: read the last l_s steps, predict the next n_pred telemetry values."""

from __future__ import annotations

import copy

import numpy as np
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


def train_forecaster(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 35,
    batch_size: int = 70,
    val_frac: float = 0.2,
    patience: int = 10,
    lr: float = 1e-3,
    seed: int = 0,
    model_kwargs: dict | None = None,
) -> tuple[LSTMForecaster, dict]:
    """Train with Adam + MSE and early stopping; returns the best model and its history.

    Validation is the **last** ``val_frac`` of the windows (time order kept), so
    the model is never checked on data that comes before what it trained on.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    n_val = int(round(len(X) * val_frac))
    val_start = len(X) - n_val
    X_t, y_t = torch.from_numpy(np.asarray(X)), torch.from_numpy(np.asarray(y))
    X_tr, y_tr, X_va, y_va = X_t[:val_start], y_t[:val_start], X_t[val_start:], y_t[val_start:]

    model = LSTMForecaster(n_features=X.shape[2], n_pred=y.shape[1], **(model_kwargs or {}))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    hist = {"train_loss": [], "val_loss": [], "val_start": val_start}
    best, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), generator=gen)
        total = 0.0
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        hist["train_loss"].append(total / max(len(X_tr), 1))

        model.eval()
        with torch.no_grad():
            val = loss_fn(model(X_va), y_va).item() if n_val else hist["train_loss"][-1]
        hist["val_loss"].append(val)

        if val < best - 1e-7:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def predict_series(
    model: nn.Module, x: np.ndarray, l_s: int = 250, batch_size: int = 512
) -> np.ndarray:
    """One-step-ahead prediction of telemetry for every step of ``x``.

    ``y_hat[t]`` is the first predicted value from the window ``x[t-l_s:t]``.
    The first ``l_s`` steps have no full window and are NaN.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    y_hat = np.full(len(x), np.nan, dtype=np.float32)
    if len(x) <= l_s:
        return y_hat
    windows = sliding_window_view(x[:-1], l_s, axis=0).transpose(0, 2, 1)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            chunk = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size]))
            y_hat[l_s + i : l_s + i + len(chunk)] = model(chunk)[:, 0].numpy()
    return y_hat
