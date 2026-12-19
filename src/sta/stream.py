"""Replay recorded test telemetry as a live stream and keep an alarm log."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sta.data import load_channel
from sta.online import OnlineScorer, OnlineThreshold, StepResult, load_detector


@dataclass
class Alarm:
    chan_id: str
    start: int
    end: int | None  # None while the alarm is still open
    peak: float
    threshold: float

    @property
    def severity(self) -> float:
        """Peak smoothed error / threshold; 1.0 means just over the line."""
        return self.peak / self.threshold

    @property
    def is_open(self) -> bool:
        return self.end is None


class AlarmLog:
    """Turn per-step flags into alarm events (open on first flag, close on first clear step)."""

    def __init__(self) -> None:
        self.alarms: list[Alarm] = []
        self._open: dict[str, Alarm] = {}

    def update(self, chan_id: str, t: int, flagged: bool, e_s: float, eps: float) -> None:
        alarm = self._open.get(chan_id)
        if flagged:
            if alarm is None:
                alarm = Alarm(chan_id, start=t, end=None, peak=e_s, threshold=eps)
                self.alarms.append(alarm)
                self._open[chan_id] = alarm
            elif e_s > alarm.peak:
                alarm.peak, alarm.threshold = e_s, eps
        elif alarm is not None:
            alarm.end = t - 1
            del self._open[chan_id]

    def open_alarms(self) -> list[Alarm]:
        return list(self._open.values())

    def by_severity(self) -> list[Alarm]:
        return sorted(self.alarms, key=lambda a: a.severity, reverse=True)


@dataclass
class ChannelStep:
    result: StepResult
    flagged: bool
    threshold: float


class Replayer:
    """Feed several channels' test splits one step at a time, in lock-step.

    Channels without a trained model are listed in ``skipped`` with the reason.
    ``history[chan]`` keeps everything seen so far, for plotting.
    """

    def __init__(
        self,
        chan_ids: list[str],
        data_dir: Path,
        models_dir: Path,
        detector_kwargs: dict | None = None,
        threshold_kwargs: dict | None = None,
    ):
        self.channels: dict[str, np.ndarray] = {}
        self.skipped: dict[str, str] = {}
        self._scorers: dict[str, OnlineScorer] = {}
        self._thresholds: dict[str, OnlineThreshold] = {}
        for chan in chan_ids:
            try:
                x = load_channel(chan, "test", data_dir).astype(np.float32)
                det = load_detector(chan, x.shape[1], models_dir, **(detector_kwargs or {}))
            except FileNotFoundError as err:
                self.skipped[chan] = str(err)
                continue
            self.channels[chan] = x
            self._scorers[chan] = OnlineScorer(det)
            self._thresholds[chan] = OnlineThreshold(**(threshold_kwargs or {}))
        self.history = {
            c: {"value": [], "y_hat": [], "e_s": [], "flagged": [], "threshold": []} for c in self.channels
        }
        self.log = AlarmLog()
        self.t = 0

    @property
    def done(self) -> bool:
        return all(self.t >= len(x) for x in self.channels.values())

    def step(self) -> dict[str, ChannelStep]:
        """Advance every channel that still has data by exactly one step."""
        out: dict[str, ChannelStep] = {}
        for chan, x in self.channels.items():
            if self.t >= len(x):
                continue
            r = self._scorers[chan].step(x[self.t])
            flagged, eps = (False, float("inf")) if np.isnan(r.y_hat) else self._thresholds[chan].update(r.e_s)
            self.log.update(chan, self.t, flagged, r.e_s, eps)
            h = self.history[chan]
            h["value"].append(r.value)
            h["y_hat"].append(r.y_hat)
            h["e_s"].append(r.e_s)
            h["flagged"].append(flagged)
            h["threshold"].append(eps)
            out[chan] = ChannelStep(r, flagged, eps)
        self.t += 1
        return out
