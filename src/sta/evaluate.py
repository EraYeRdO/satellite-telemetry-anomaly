"""Shared scoring helpers for the run scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sta.metrics import Event, detection_latency, event_scores, false_alarms_per_10k


def score_channel(chan_id: str, spacecraft: str, true: list[Event], pred: list[Event], n_steps: int) -> dict:
    """One results row for one channel."""
    s = event_scores(true=true, pred=pred)
    lat = [v for v in detection_latency(true, pred) if v is not None]
    return {
        "chan_id": chan_id,
        "spacecraft": spacecraft,
        "n_true": len(true),
        "n_pred": len(pred),
        **{k: s[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
        "false_alarms_per_10k": false_alarms_per_10k(true, pred, n_steps),
        "mean_latency": float(np.mean(lat)) if lat else np.nan,
        "test_steps": n_steps,
    }


def summarise(df: pd.DataFrame, name: str) -> dict:
    """Pooled event-wise scores over a group of channels (an ``ALL`` row)."""
    tp, fp, fn, n_pred = df.tp.sum(), df.fp.sum(), df.fn.sum(), df.n_pred.sum()
    precision = (n_pred - fp) / n_pred if n_pred else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "chan_id": "ALL",
        "spacecraft": name,
        "n_true": df.n_true.sum(),
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarms_per_10k": fp * 10_000 / df.test_steps.sum(),
        "mean_latency": df.mean_latency.mean(),
        "test_steps": df.test_steps.sum(),
    }


def with_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Channel rows followed by one ``ALL`` row per spacecraft."""
    summary = [summarise(g, sc) for sc, g in df.groupby("spacecraft")]
    return pd.concat([df, pd.DataFrame(summary)], ignore_index=True)


SUMMARY_COLS = ["spacecraft", "n_true", "tp", "fp", "fn", "precision", "recall", "f1", "false_alarms_per_10k", "mean_latency"]
