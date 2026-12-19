"""Step-by-step (streaming) use of trained LSTM detectors."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sta.lstm import LSTMForecaster
from sta.lstm_detector import LSTMDetector
from sta.threshold import find_threshold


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



@dataclass
class StepResult:
    """What the scorer knows about one new time step."""

    t: int
    value: float  # observed telemetry (column 0)
    y_hat: float  # predicted telemetry (nan before a full window)
    error: float  # |value - y_hat| (nan before a full window)
    e_s: float  # smoothed error, 0 before a full window


class OnlineScorer:
    """Score one channel step by step, using only the past.

    Gives the same smoothed errors as ``LSTMDetector.score`` on the full series:
    the prediction for step t comes from the ``l_s`` steps before it, and the
    EWMA is pandas' adjusted form, kept as a running numerator/denominator.
    """

    def __init__(self, detector: LSTMDetector):
        self.det = detector
        self.l_s = detector.l_s
        self.alpha = 2.0 / (detector.smoothing_span + 1.0)
        self.buffer: deque[np.ndarray] = deque(maxlen=self.l_s)
        self._num = 0.0
        self._den = 0.0
        self.t = 0

    def step(self, x_t: np.ndarray) -> StepResult:
        x_t = np.atleast_1d(np.asarray(x_t, dtype=np.float32))
        value = float(x_t[0])
        y_hat = error = float("nan")
        e_s = 0.0
        if len(self.buffer) == self.l_s:
            window = torch.from_numpy(np.stack(self.buffer)[None])
            with torch.no_grad():
                y_hat = float(self.det.model_(window)[0, 0])
            error = abs(value - y_hat)
            self._num = error + (1 - self.alpha) * self._num
            self._den = 1.0 + (1 - self.alpha) * self._den
            e_s = self._num / self._den
        self.buffer.append(x_t)
        result = StepResult(self.t, value, y_hat, error, e_s)
        self.t += 1
        return result


class OnlineThreshold:
    """Dynamic threshold for a stream of smoothed errors, using only the past.

    Every ``refresh`` steps, re-run the NDT search on the last ``window``
    errors, leaving out points that were already flagged (so one big alarm does
    not hide the next one). No alarms until ``min_history`` errors are seen.
    """

    def __init__(self, window: int = 2100, refresh: int = 100, min_history: int = 500):
        self.window, self.refresh, self.min_history = window, refresh, min_history
        self._errors: deque[float] = deque(maxlen=window)
        self._flags: deque[bool] = deque(maxlen=window)
        self.eps = float("inf")
        self.n = 0

    def update(self, e_s: float) -> tuple[bool, float]:
        """Add one smoothed error; return (above threshold?, current threshold)."""
        self.n += 1
        self._errors.append(float(e_s))
        self._flags.append(False)  # kept aligned with _errors; set below
        if self.n >= self.min_history and self.n % self.refresh == 0:
            history = np.array(self._errors)
            normal = history[~np.array(self._flags)]
            self.eps = find_threshold(normal if normal.size else history)
        flagged = bool(e_s >= self.eps)
        self._flags[-1] = flagged
        return flagged, self.eps
