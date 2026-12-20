"""Run both detectors on ESA Mission 1 channels 41-46 (ESA-ADB lightweight subset).

Usage (from the repo root):
    python scripts/run_esa.py [--rule 5min] [--channels 41 42 43 44 45 46]

Train: mission start to 2000-11-01 (ESA's "10 months" split).
Test:  after 2007-01-01 (ESA's test split) to the end of each channel.
Resumable: finished (channel, detector) pairs are kept in a .partial.csv.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sta.baseline import IsolationForestDetector
from sta.esa import load_esa_channel, load_esa_events
from sta.evaluate import score_channel
from sta.lstm_detector import LSTMDetector
from sta.metrics import false_alarms_per_day


def scale_like_train(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Min-max scale to [-1, 1] using the train range only (SMAP/MSL come scaled this way)."""
    lo, hi = float(np.min(train)), float(np.max(train))
    span = hi - lo if hi > lo else 1.0
    f = lambda a: (2 * (a - lo) / span - 1).astype(np.float32)
    return f(train), f(test)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission", type=Path, default=Path("data/esa/ESA-Mission1"))
    ap.add_argument("--channels", type=int, nargs="+", default=[41, 42, 43, 44, 45, 46])
    ap.add_argument("--rule", default="5min")
    ap.add_argument("--train-start", default="2000-01-01")
    ap.add_argument("--train-end", default="2000-11-01")
    ap.add_argument("--test-start", default="2007-01-01")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--max-train-windows", type=int, default=20_000)
    ap.add_argument("--out", type=Path, default=Path("results/esa_mission1_lightweight.csv"))
    ap.add_argument("--models", type=Path, default=Path("models/esa"))
    args = ap.parse_args()

    step_seconds = pd.Timedelta(args.rule).total_seconds()
    partial = args.out.with_suffix(".partial.csv")
    rows = pd.read_csv(partial).to_dict("records") if partial.exists() else []
    done = {(r["chan_id"], r["detector"]) for r in rows}
    args.models.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for n in args.channels:
        chan = f"channel_{n}"
        train_s = load_esa_channel(args.mission, chan, args.train_start, args.train_end, rule=args.rule)
        test_s = load_esa_channel(args.mission, chan, args.test_start, None, rule=args.rule)
        true = load_esa_events(args.mission, chan, test_s.index)
        train, test = scale_like_train(train_s.to_numpy(), test_s.to_numpy())
        print(f"{chan}: train {len(train):,} steps, test {len(test):,} steps, {len(true)} labelled events", flush=True)

        detectors = {
            "Isolation Forest": lambda: IsolationForestDetector(),
            "LSTM": lambda: LSTMDetector(epochs=args.epochs, max_train_windows=args.max_train_windows, seed=0),
        }
        for name, make in detectors.items():
            if (chan, name) in done:
                continue
            t0 = time.time()
            det = make().fit(train if name == "Isolation Forest" else train[:, None])
            pred = det.predict(test if name == "Isolation Forest" else test[:, None])
            if name == "LSTM":
                torch.save(det.model_.state_dict(), args.models / f"{chan}.pt")
            row = score_channel(chan, "ESA-Mission1", true, pred, len(test))
            row.update(
                detector=name,
                false_alarms_per_day=false_alarms_per_day(true, pred, len(test), step_seconds),
                rule=args.rule,
                seconds=round(time.time() - t0, 1),
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(partial, index=False)
            print(f"  {name}: tp={row['tp']} fp={row['fp']} fn={row['fn']} f1={row['f1']:.2f} ({row['seconds']}s)", flush=True)

    df = pd.DataFrame(rows)
    summary = []
    for name, g in df.groupby("detector"):
        tp, fp, fn, n_pred = g.tp.sum(), g.fp.sum(), g.fn.sum(), g.n_pred.sum()
        precision = (n_pred - fp) / n_pred if n_pred else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        days = g.test_steps.sum() * step_seconds / 86_400
        summary.append(
            dict(chan_id="ALL", spacecraft="ESA-Mission1", detector=name, n_true=g.n_true.sum(), n_pred=n_pred,
                 tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1,
                 false_alarms_per_day=fp / days if days else 0.0, mean_latency=g.mean_latency.mean(), rule=args.rule)
        )
    out = pd.concat([df, pd.DataFrame(summary)], ignore_index=True)
    out.round(4).to_csv(args.out, index=False)
    partial.unlink(missing_ok=True)
    print(f"done -> {args.out}")
    cols = ["detector", "n_true", "tp", "fp", "fn", "precision", "recall", "f1", "false_alarms_per_day", "mean_latency"]
    print(pd.DataFrame(summary)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
