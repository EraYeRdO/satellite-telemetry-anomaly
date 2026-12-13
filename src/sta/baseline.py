"""Isolation Forest baseline on rolling-window shape features."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from sta.features import window_features
from sta.metrics import Event, mask_to_events


class IsolationForestDetector:
    """Fit on a clean training series, then flag windows that look unusual.

    The alarm threshold is the ``quantile`` of anomaly scores on the training
    series, so roughly ``1 - quantile`` of normal data would raise an alarm.
    """

    def __init__(self, window: int = 30, quantile: float = 0.99, random_state: int = 0):
        self.window = window
        self.quantile = quantile
        self.random_state = random_state

    def _features(self, x: np.ndarray) -> np.ndarray:
        return window_features(np.asarray(x, dtype=float), window=self.window)

    def fit(self, x_train: np.ndarray) -> "IsolationForestDetector":
        f = self._features(x_train)
        # RobustScaler: median/IQR scaling, so rare extreme values don't dominate.
        self.scaler_ = RobustScaler().fit(f)
        self.model_ = IsolationForest(n_estimators=200, random_state=self.random_state)
        self.model_.fit(self.scaler_.transform(f))
        self.threshold_ = float(np.quantile(self.score(x_train), self.quantile))
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        """Anomaly score per time step; higher means more anomalous."""
        f = self.scaler_.transform(self._features(x))
        return -self.model_.score_samples(f)

    def predict(self, x: np.ndarray) -> list[Event]:
        """Alarm events where the score is above the training threshold."""
        return mask_to_events(self.score(x) > self.threshold_)
