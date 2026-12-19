"""Run the Isolation Forest baseline on every SMAP/MSL channel.

Usage (from the repo root):
    python scripts/run_baseline.py [--data data] [--out results/baseline_smap_msl.csv]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from sta.baseline import IsolationForestDetector
from sta.data import load_channel, load_labels
from sta.evaluate import SUMMARY_COLS, score_channel, with_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/baseline_smap_msl.csv"))
    args = ap.parse_args()

    labels = load_labels(args.data / "labeled_anomalies.csv")
    t0 = time.time()
    rows = []
    for r in labels.itertuples():
        train = load_channel(r.chan_id, "train", args.data)[:, 0]
        test = load_channel(r.chan_id, "test", args.data)[:, 0]  # labels refer to test only
        pred = IsolationForestDetector().fit(train).predict(test)
        rows.append(score_channel(r.chan_id, r.spacecraft, r.events, pred, len(test)))
    out = with_summary(pd.DataFrame(rows))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(args.out, index=False)
    print(f"{len(rows)} channels in {time.time() - t0:.0f}s -> {args.out}")
    print(out[out.chan_id == "ALL"][SUMMARY_COLS].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
