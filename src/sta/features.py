"""Rolling-window shape features for one telemetry channel."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = ("mean", "std", "slope")


def window_features(x: np.ndarray, window: int = 30) -> np.ndarray:
    """Rolling mean, std and least-squares slope over the last ``window`` steps.

    Returns an array of shape ``(len(x), 3)``. The first rows use the shorter
    window that is available, so there are no NaNs. Std uses ddof=0.
    """
    s = pd.Series(np.asarray(x, dtype=float))
    roll = s.rolling(window, min_periods=1)
    mean = roll.mean()
    std = roll.std(ddof=0)

    # Slope = cov(t, x) / var(t) over each window, from rolling means.
    t = pd.Series(np.arange(len(s), dtype=float))
    n = t.rolling(window, min_periods=1).count()
    t_mean = t.rolling(window, min_periods=1).mean()
    cov = (t * s).rolling(window, min_periods=1).mean() - t_mean * mean
    var_t = (t * t).rolling(window, min_periods=1).mean() - t_mean**2
    slope = np.where(n > 1, cov / var_t.where(var_t > 0, 1.0), 0.0)

    out = np.column_stack([mean, std.fillna(0.0), slope])
    out[np.abs(out) < 1e-12] = 0.0
    return out
