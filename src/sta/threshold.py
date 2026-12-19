"""Prediction-error smoothing and dynamic thresholding."""

from __future__ import annotations

import numpy as np
import pandas as pd


def smooth_errors(e: np.ndarray, span: int = 105) -> np.ndarray:
    """Exponentially weighted moving average of absolute errors.

    Telemanom's span: batch 70 x window 30 x 5% = 105. Leading NaNs (steps the
    model could not score) become 0.
    """
    s = pd.Series(np.abs(np.asarray(e, dtype=float))).ewm(span=span, ignore_na=True).mean()
    return s.fillna(0.0).to_numpy()
