"""Load NASA SMAP/MSL telemetry channels and their labelled anomalies.

Layout expected under ``data_dir``::

    data/
      labeled_anomalies.csv
      train/<chan_id>.npy
      test/<chan_id>.npy

Label indices in ``labeled_anomalies.csv`` refer to the **test** split only.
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
    return pd.DataFrame(
        {
            "chan_id": raw["chan_id"],
            "spacecraft": raw["spacecraft"],
            "events": events,
            "num_values": raw["num_values"],
        }
    )


def load_channel(chan_id: str, split: Split, data_dir: Path) -> np.ndarray:
    """Load one channel as an array of shape (T, n_features); column 0 is telemetry."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    return np.load(Path(data_dir) / split / f"{chan_id}.npy")
