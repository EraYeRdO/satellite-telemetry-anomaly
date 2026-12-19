"""Train and run the LSTM detector on every SMAP/MSL channel.

Usage (from the repo root):
    python scripts/run_lstm.py [--data data] [--out results/lstm_smap_msl.csv] [--epochs 35]

Takes about an hour on a laptop CPU. Progress is saved after every channel, so
an interrupted run continues where it stopped when started again.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sta.data import load_channel, load_labels
from sta.evaluate import SUMMARY_COLS, score_channel, with_summary
from sta.lstm_detector import LSTMDetector


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/lstm_smap_msl.csv"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args()

    labels = load_labels(args.data / "labeled_anomalies.csv")
    partial = args.out.with_suffix(".partial.csv")
    done = pd.read_csv(partial) if partial.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    finished = set(done.chan_id) if len(done) else set()
    args.models.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for i, r in enumerate(labels.itertuples(), start=1):
        if r.chan_id in finished:
            continue
        t0 = time.time()
        train = load_channel(r.chan_id, "train", args.data)
        test = load_channel(r.chan_id, "test", args.data)  # labels refer to test only
        det = LSTMDetector(epochs=args.epochs, seed=0).fit(train)
        pred = det.predict(test)
        torch.save(det.model_.state_dict(), args.models / f"{r.chan_id}.pt")
        row = score_channel(r.chan_id, r.spacecraft, r.events, pred, len(test))
        row["mean_severity"] = float(np.mean(det.severities_)) if det.severities_ else np.nan
        row["train_seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        pd.DataFrame(rows).to_csv(partial, index=False)
        print(f"[{i}/{len(labels)}] {r.chan_id}: f1={row['f1']:.2f} fp={row['fp']} ({row['train_seconds']}s)", flush=True)

    out = with_summary(pd.DataFrame(rows))
    out.round(4).to_csv(args.out, index=False)
    partial.unlink(missing_ok=True)
    print(f"done -> {args.out}")
    print(out[out.chan_id == "ALL"][SUMMARY_COLS].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
