"""LSTM forecaster + smoothed errors + dynamic threshold, behind the baseline's interface."""

from __future__ import annotations

import numpy as np

from sta.lstm import predict_series, train_forecaster
from sta.metrics import Event, mask_to_events
from sta.sequences import make_windows
from sta.threshold import find_threshold, prune, severity, smooth_errors


class LSTMDetector:
    """Telemanom-style detector with ``fit`` / ``score`` / ``predict``.

    ``x`` arrays are (T, F): column 0 is telemetry, the rest are command flags.
    After ``predict``, ``threshold_`` and ``severities_`` (one per event) are set.
    """

    def __init__(
        self,
        l_s: int = 250,
        n_pred: int = 10,
        epochs: int = 35,
        batch_size: int = 70,
        patience: int = 10,
        smoothing_span: int = 105,
        prune_p: float = 0.13,
        max_rounds: int = 3,
        max_train_windows: int | None = None,
        seed: int = 0,
        model_kwargs: dict | None = None,
    ):
        self.l_s, self.n_pred = l_s, n_pred
        self.epochs, self.batch_size, self.patience = epochs, batch_size, patience
        self.smoothing_span, self.prune_p = smoothing_span, prune_p
        self.max_rounds = max_rounds
        self.max_train_windows = max_train_windows
        self.seed, self.model_kwargs = seed, model_kwargs

    def fit(self, x_train: np.ndarray) -> "LSTMDetector":
        X, y = make_windows(x_train, l_s=self.l_s, n_pred=self.n_pred)
        if len(X) == 0:
            raise ValueError(f"train series too short for l_s={self.l_s}, n_pred={self.n_pred}")
        if self.max_train_windows and len(X) > self.max_train_windows:
            # evenly spaced windows across the whole train period; time order kept
            keep = np.linspace(0, len(X) - 1, self.max_train_windows).round().astype(int)
            X, y = X[keep], y[keep]
        self.model_, self.history_ = train_forecaster(
            X,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            patience=self.patience,
            seed=self.seed,
            model_kwargs=self.model_kwargs,
        )
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        """Smoothed absolute prediction error per step; the first ``l_s`` steps are 0."""
        x = np.asarray(x, dtype=np.float32)
        x2 = x if x.ndim == 2 else x[:, None]
        y_hat = predict_series(self.model_, x2, l_s=self.l_s)
        e_s = smooth_errors(x2[:, 0] - y_hat, span=self.smoothing_span)
        e_s[: self.l_s] = 0.0
        return e_s

    def predict(self, x: np.ndarray) -> list[Event]:
        """Alarm events after iterative dynamic thresholding and pruning.

        One large anomaly inflates the error std and hides smaller ones behind a
        high threshold. So after each round the flagged points are set aside and
        the threshold is searched again on what is left, up to ``max_rounds``
        times or until a round flags nothing new. Pruning then removes events
        that do not clearly stand out from the largest remaining normal error.
        """
        e_s = self.score(x)
        if len(e_s) <= self.l_s:
            self.threshold_, self.severities_ = float("nan"), []
            return []
        flagged = np.zeros(len(e_s), dtype=bool)
        set_aside = np.zeros(len(e_s), dtype=bool)  # flagged events plus their smoothing tail
        set_aside[: self.l_s] = True
        eps = np.inf
        for _ in range(self.max_rounds):
            new_eps = find_threshold(e_s[~set_aside])
            new = (e_s >= new_eps) & ~set_aside
            if not new.any():
                break
            eps = new_eps
            flagged |= new
            for s, e in mask_to_events(new):
                set_aside[max(s - self.smoothing_span, 0) : e + self.smoothing_span + 1] = True
        self.threshold_ = float(eps if np.isfinite(eps) else find_threshold(e_s[self.l_s :]))
        events = prune(mask_to_events(flagged), e_s, self.threshold_, p=self.prune_p)
        self.severities_ = severity(events, e_s, self.threshold_)
        return events
