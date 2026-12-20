import numpy as np
import pytest

from sta.metrics import (
    detection_latency,
    event_scores,
    false_alarms_per_10k,
    mask_to_events,
)


def test_mask_to_events_open_end():
    assert mask_to_events(np.array([0, 1, 1, 0, 1])) == [(1, 2), (4, 4)]


def test_mask_to_events_empty():
    assert mask_to_events(np.zeros(5, dtype=bool)) == []


def test_one_alarm_two_events():
    s = event_scores(true=[(0, 5), (8, 12)], pred=[(4, 9)])
    assert (s["tp"], s["fp"], s["fn"]) == (2, 0, 0)
    assert s["recall"] == 1.0


def test_two_alarms_one_event():
    s = event_scores(true=[(0, 10)], pred=[(1, 2), (5, 6)])
    assert (s["tp"], s["fp"], s["fn"]) == (1, 0, 0)
    assert s["precision"] == 1.0


def test_missed_event_and_false_alarm():
    s = event_scores(true=[(0, 5), (20, 25)], pred=[(2, 3), (40, 41)])
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)
    assert s["precision"] == pytest.approx(0.5)
    assert s["recall"] == pytest.approx(0.5)
    assert s["f1"] == pytest.approx(0.5)


def test_no_predictions_gives_zero_not_nan():
    s = event_scores(true=[(0, 5)], pred=[])
    assert s["precision"] == 0.0 and s["f1"] == 0.0


def test_false_alarm_rate():
    pred = [(100, 101), (500, 510)]
    assert false_alarms_per_10k(true=[], pred=pred, n_steps=20_000) == 1.0


def test_latency():
    assert detection_latency(true=[(10, 20)], pred=[(13, 15)]) == [3]
    assert detection_latency(true=[(10, 20)], pred=[]) == [None]
    assert detection_latency(true=[(10, 20)], pred=[(5, 12)]) == [0]


def test_false_alarms_per_day():
    from sta.metrics import false_alarms_per_day

    steps = 2 * 24 * 12  # two days of 5-minute steps
    pred = [(10, 11), (100, 101), (300, 305)]
    assert false_alarms_per_day(true=[], pred=pred, n_steps=steps, step_seconds=300) == pytest.approx(1.5)
