"""Event-wise anomaly detection metrics.

An *event* is an inclusive index range ``(start, end)``.

* A true event is **detected** if any predicted event overlaps it.
* A predicted event is a **false positive** if it overlaps no true event.

This avoids point-adjust scoring, which inflates results
(Kim et al., AAAI 2022).
"""

from __future__ import annotations

import numpy as np

Event = tuple[int, int]


def _overlaps(a: Event, b: Event) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def mask_to_events(mask: np.ndarray) -> list[Event]:
    """Turn a boolean mask into a list of inclusive (start, end) events."""
    m = np.asarray(mask, dtype=bool).astype(np.int8)
    diff = np.diff(np.concatenate(([0], m, [0])))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def event_scores(true: list[Event], pred: list[Event]) -> dict[str, float]:
    """Event-wise precision, recall and F1, plus raw tp/fp/fn counts."""
    tp = sum(any(_overlaps(t, p) for p in pred) for t in true)
    fn = len(true) - tp
    fp = sum(not any(_overlaps(p, t) for t in true) for p in pred)
    n_pred_ok = len(pred) - fp
    precision = n_pred_ok / len(pred) if pred else 0.0
    recall = tp / len(true) if true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def detection_latency(true: list[Event], pred: list[Event]) -> list[int | None]:
    """Steps from each true event's start to the first overlapping alarm (None if missed)."""
    out: list[int | None] = []
    for t in true:
        hits = [max(p[0], t[0]) for p in pred if _overlaps(t, p)]
        out.append(min(hits) - t[0] if hits else None)
    return out


def false_alarms_per_10k(true: list[Event], pred: list[Event], n_steps: int) -> float:
    """False-positive alarms per 10,000 time steps."""
    fp = sum(not any(_overlaps(p, t) for t in true) for p in pred)
    return fp * 10_000 / n_steps


def false_alarms_per_day(true: list[Event], pred: list[Event], n_steps: int, step_seconds: float) -> float:
    """False-positive alarms per day of telemetry, for data with a known sampling interval."""
    fp = sum(not any(_overlaps(p, t) for t in true) for p in pred)
    days = n_steps * step_seconds / 86_400
    return fp / days if days else 0.0
