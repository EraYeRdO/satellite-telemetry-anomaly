"""Side-by-side summary of the baseline and LSTM results.

Usage (from the repo root):
    python scripts/compare.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RESULTS = Path("results")
RUNS = {"Isolation Forest": "baseline_smap_msl.csv", "LSTM": "lstm_smap_msl.csv"}
COLS = ["precision", "recall", "f1", "fp", "false_alarms_per_10k", "mean_latency"]


def main() -> None:
    parts = []
    for name, file in RUNS.items():
        df = pd.read_csv(RESULTS / file)
        summary = df[df.chan_id == "ALL"][["spacecraft", *COLS]].copy()
        summary.insert(0, "detector", name)
        parts.append(summary)
    table = pd.concat(parts).sort_values(["spacecraft", "detector"]).round(3)
    table.to_csv(RESULTS / "comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
