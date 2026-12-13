"""Load NASA SMAP/MSL telemetry channels and their labelled anomalies.

Layout expected under ``data_dir``::

    data/
      labeled_anomalies.csv
      train/<chan_id>.npy
      test/<chan_id>.npy

Label indices in ``labeled_anomalies.csv`` refer to the **test** split only.
The CSV lists channel P-2 twice with overlapping events; ``load_labels``
merges duplicate channels into one row.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

Split = Literal["train", "test"]


def load_labels(path: Path) -> pd.DataFrame:
    """Read the labels CSV and parse anomaly sequences into (start, end) tuples."""
    raw = pd.read_csv(path)
    events = raw["anomaly_sequences"].map(
        lambda s: [(int(a), int(b)) for a, b in ast.literal_eval(s)]
    )
    df = pd.DataFrame(
        {
            "chan_id": raw["chan_id"],
            "spacecraft": raw["spacecraft"],
            "events": events,
            "num_values": raw["num_values"],
        }
    )
    return (
        df.groupby("chan_id", sort=False)
        .agg(
            spacecraft=("spacecraft", "first"),
            events=("events", lambda col: _merge_events([e for ev in col for e in ev])),
            num_values=("num_values", "first"),
        )
        .reset_index()
    )


def _merge_events(events: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort events and merge any that overlap or touch."""
    merged: list[tuple[int, int]] = []
    for s, e in sorted(events):
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def load_channel(chan_id: str, split: Split, data_dir: Path) -> np.ndarray:
    """Load one channel as an array of shape (T, n_features); column 0 is telemetry."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    return np.load(Path(data_dir) / split / f"{chan_id}.npy")
