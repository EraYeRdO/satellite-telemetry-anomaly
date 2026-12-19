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


def _n_sequences(mask: np.ndarray) -> int:
    m = mask.astype(np.int8)
    return int(np.sum(np.diff(np.concatenate(([0], m))) == 1))


def find_threshold(
    e_s: np.ndarray, z_range: np.ndarray = np.arange(2.5, 12.5, 0.5)
) -> float:
    """Non-parametric dynamic threshold (Hundman et al. 2018, Telemanom).

    For each z, try ``eps = mean + z * std``. Removing the points above ``eps``
    should lower the mean and std of the errors a lot, while flagging few points
    in few sequences. Pick the z that maximises::

        (Δmean / mean + Δstd / std) / (n_anomalous + n_sequences ** 2)

    Candidates that would flag half the series or more are skipped. If no z
    flags anything, the threshold is the largest candidate.
    """
    e_s = np.asarray(e_s, dtype=float)
    mean, std = float(np.mean(e_s)), float(np.std(e_s))
    if std == 0 or mean == 0:
        return mean + 1e-9  # nothing stands out; above every point

    best_eps, best_score = mean + float(z_range[-1]) * std, -np.inf
    for z in z_range:
        eps = mean + float(z) * std
        above = e_s >= eps
        n_anom = int(above.sum())
        if n_anom == 0 or n_anom >= 0.5 * len(e_s):
            continue
        below = e_s[~above]
        d_mean = mean - below.mean()
        d_std = std - below.std()
        score = (d_mean / mean + d_std / std) / (n_anom + _n_sequences(above) ** 2)
        if score > best_score:
            best_score, best_eps = score, eps
    return best_eps
