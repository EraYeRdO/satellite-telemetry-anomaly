"""Turn a channel into (input window, next values) training pairs."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def make_windows(
    x: np.ndarray, l_s: int = 250, n_pred: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Slide over ``x`` and pair each ``l_s``-step window with the next ``n_pred`` values.

    ``x`` has shape (T, F) or (T,). Inputs keep all F features (telemetry plus
    command flags); targets are the telemetry column 0 only.

    Returns ``X`` of shape (N, l_s, F) and ``y`` of shape (N, n_pred), with
    N = T - l_s - n_pred + 1, or 0 when the series is too short.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x) - l_s - n_pred + 1
    if n <= 0:
        return (
            np.empty((0, l_s, x.shape[1]), dtype=np.float32),
            np.empty((0, n_pred), dtype=np.float32),
        )
    # sliding_window_view gives (T - l_s + 1, F, l_s); move time to axis 1.
    X = sliding_window_view(x, l_s, axis=0)[:n].transpose(0, 2, 1)
    y = sliding_window_view(x[l_s:, 0], n_pred)[:n]
    return np.ascontiguousarray(X), np.ascontiguousarray(y)
