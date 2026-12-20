"""Load ESA Anomalies Dataset channels and labels (ESA-ADB, Mission 1 layout).

Layout::

    ESA-Mission1/
      channels/channel_<n>.zip   # pickled DataFrame, DatetimeIndex, one column
      labels.csv                 # ID, Channel, StartTime, EndTime
      anomaly_types.csv          # ID, Category, ...

Resampling follows ESA's preparation script: zero-order hold (last known
value), and monotonic counters (channels 4-11) are differenced first.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sta.metrics import Event, mask_to_events

MONOTONIC_CHANNELS = range(4, 12)


def _channel_number(channel: str) -> int:
    return int(channel.split("_")[1])


def _naive(t) -> pd.Timestamp:
    """Timestamp without timezone (ESA labels are UTC with a 'Z'; channel indexes are naive)."""
    ts = pd.Timestamp(t)
    return ts.tz_convert(None) if ts.tzinfo else ts


def load_esa_channel(mission_dir: Path, channel: str, start, end=None, rule: str = "5min") -> pd.Series:
    """One channel between ``start`` and ``end`` (default: its last sample), on a regular ``rule`` grid."""
    raw = pd.read_pickle(Path(mission_dir) / "channels" / f"{channel}.zip")
    s = raw.iloc[:, 0].astype(float)
    s.index = pd.to_datetime(s.index)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if _channel_number(channel) in MONOTONIC_CHANNELS:
        s = pd.Series(np.diff(s.to_numpy(), prepend=s.iloc[0]), index=s.index)
    start = pd.Timestamp(start)
    end = s.index[-1] if end is None else pd.Timestamp(end)
    grid = pd.date_range(start.floor(rule), end.floor(rule), freq=rule)
    out = s.reindex(s.index.union(grid)).ffill().reindex(grid)
    return out.bfill().rename(channel)


def load_esa_events(
    mission_dir: Path,
    channel: str,
    index: pd.DatetimeIndex,
    categories: tuple[str, ...] = ("Anomaly", "Rare Event"),
) -> list[Event]:
    """Labelled events of ``channel`` as (start, end) positions in ``index``.

    Each label covers every grid step whose interval [t, t + step) overlaps it,
    so even a few-second label marks at least one step. Labels outside the
    index are dropped and labels crossing its edges are clipped.
    """
    mission_dir = Path(mission_dir)
    labels = pd.read_csv(mission_dir / "labels.csv")
    types = pd.read_csv(mission_dir / "anomaly_types.csv")[["ID", "Category"]]
    labels = labels[labels.Channel == channel].merge(types, on="ID", how="left")
    labels = labels[labels.Category.isin(categories)]

    mask = np.zeros(len(index), dtype=bool)
    step = index[1] - index[0] if len(index) > 1 else pd.Timedelta(0)
    starts = index.to_numpy()
    for row in labels.itertuples():
        t0, t1 = _naive(row.StartTime), _naive(row.EndTime)
        hit = (starts + step > np.datetime64(t0)) & (starts <= np.datetime64(t1))
        mask |= hit
    return mask_to_events(mask)
