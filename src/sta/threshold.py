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
    return s.fillna(0.0).to_numpy(copy=True)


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


def prune(
    events: list[tuple[int, int]], e_s: np.ndarray, eps: float, p: float = 0.13
) -> list[tuple[int, int]]:
    """Drop alarms that barely stand out from the largest normal error (Telemanom).

    Sort each event's peak error, plus the largest non-anomalous error, from high
    to low. Walking down the list, a drop of at least ``p`` (13%) between two
    neighbours marks a real gap; events below the last such gap are removed.
    """
    if not events:
        return []
    e_s = np.asarray(e_s, dtype=float)
    peaks = np.array([e_s[s : e + 1].max() for s, e in events])
    normal = e_s[e_s < eps]
    values = np.append(np.sort(peaks)[::-1], normal.max() if normal.size else 0.0)

    keep_n = 0
    for i in range(len(values) - 1):
        if values[i] > 0 and (values[i] - values[i + 1]) / values[i] >= p:
            keep_n = i + 1
    keep_peaks = set(np.sort(peaks)[::-1][:keep_n].tolist())
    return [ev for ev, pk in zip(events, peaks) if pk in keep_peaks]


def severity(events: list[tuple[int, int]], e_s: np.ndarray, eps: float) -> list[float]:
    """Peak smoothed error of each event divided by the threshold (1.0 = just over)."""
    e_s = np.asarray(e_s, dtype=float)
    return [float(e_s[s : e + 1].max() / eps) for s, e in events]
