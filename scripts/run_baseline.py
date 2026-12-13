"""Run the Isolation Forest baseline on every SMAP/MSL channel.

Usage (from the repo root):
    python scripts/run_baseline.py [--data data] [--out results/baseline_smap_msl.csv]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sta.baseline import IsolationForestDetector
from sta.data import load_channel, load_labels
from sta.metrics import detection_latency, event_scores, false_alarms_per_10k


def evaluate_channel(row, data_dir: Path, **detector_kwargs) -> dict:
    train = load_channel(row.chan_id, "train", data_dir)[:, 0]
    test = load_channel(row.chan_id, "test", data_dir)[:, 0]  # labels refer to test only
    pred = IsolationForestDetector(**detector_kwargs).fit(train).predict(test)
    s = event_scores(true=row.events, pred=pred)
    lat = [v for v in detection_latency(row.events, pred) if v is not None]
    return {
        "chan_id": row.chan_id,
        "spacecraft": row.spacecraft,
        "n_true": len(row.events),
        "n_pred": len(pred),
        **{k: s[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
        "false_alarms_per_10k": false_alarms_per_10k(row.events, pred, len(test)),
        "mean_latency": float(np.mean(lat)) if lat else np.nan,
        "test_steps": len(test),
    }


def summarise(df: pd.DataFrame, name: str) -> dict:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/baseline_smap_msl.csv"))
    args = ap.parse_args()

    labels = load_labels(args.data / "labeled_anomalies.csv")
    t0 = time.time()
    rows = [evaluate_channel(r, args.data) for r in labels.itertuples()]
    df = pd.DataFrame(rows)
    summary = [summarise(g, sc) for sc, g in df.groupby("spacecraft")]
    out = pd.concat([df, pd.DataFrame(summary)], ignore_index=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(args.out, index=False)
    print(f"{len(df)} channels in {time.time() - t0:.0f}s -> {args.out}")
    print(pd.DataFrame(summary)[["spacecraft", "n_true", "tp", "fp", "fn", "precision", "recall", "f1", "false_alarms_per_10k", "mean_latency"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
