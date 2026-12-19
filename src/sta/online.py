"""Step-by-step (streaming) use of trained LSTM detectors."""

from __future__ import annotations

from pathlib import Path

import torch

from sta.lstm import LSTMForecaster
from sta.lstm_detector import LSTMDetector


def load_detector(
    chan_id: str, n_features: int, models_dir: Path = Path("models"), **detector_kwargs
) -> LSTMDetector:
    """Rebuild a fitted ``LSTMDetector`` from ``models/<chan_id>.pt`` (saved by run_lstm.py)."""
    path = Path(models_dir) / f"{chan_id}.pt"
    if not path.exists():
        raise FileNotFoundError(f"no trained model for channel {chan_id} at {path}; run scripts/run_lstm.py first")
    det = LSTMDetector(**detector_kwargs)
    model = LSTMForecaster(n_features=n_features, n_pred=det.n_pred, **(det.model_kwargs or {}))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    det.model_ = model
    return det
