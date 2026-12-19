from pathlib import Path

import numpy as np
import pytest
import torch

from sta.lstm_detector import LSTMDetector
from sta.stream import AlarmLog, Replayer

FAST = dict(l_s=20, n_pred=5, epochs=1, batch_size=32, model_kwargs=dict(hidden=8, layers=1, dropout=0.0))


def test_alarm_opens_and_closes():
    log = AlarmLog()
    for t, (f, e) in enumerate([(False, 0.1), (True, 0.6), (True, 0.9), (False, 0.2)]):
        log.update("P-1", t, f, e, eps=0.5)
    (a,) = log.alarms
    assert (a.start, a.end) == (1, 2)
    assert a.peak == pytest.approx(0.9)
    assert a.severity == pytest.approx(1.8)


def test_open_alarm_stays_open():
    log = AlarmLog()
    log.update("P-1", 0, True, 0.7, eps=0.5)
    log.update("P-1", 1, True, 0.8, eps=0.5)
    assert log.alarms[0].end is None
    assert log.open_alarms() == [log.alarms[0]]


def test_alarms_sorted_by_severity():
    log = AlarmLog()
    log.update("A", 0, True, 0.6, eps=0.5)
    log.update("B", 0, True, 2.0, eps=0.5)
    assert [a.chan_id for a in log.by_severity()] == ["B", "A"]


@pytest.fixture()
def tiny_world(tmp_path: Path):
    rng = np.random.default_rng(0)
    (tmp_path / "data" / "test").mkdir(parents=True)
    (tmp_path / "models").mkdir()
    for chan, n in [("A-1", 60), ("B-1", 40)]:
        np.save(tmp_path / "data" / "test" / f"{chan}.npy", rng.normal(size=(n, 3)))
        det = LSTMDetector(seed=0, **FAST).fit(rng.normal(size=(100, 3)).astype(np.float32))
        torch.save(det.model_.state_dict(), tmp_path / "models" / f"{chan}.pt")
    return tmp_path


def test_replayer_steps_one_at_a_time(tiny_world):
    rp = Replayer(["A-1", "B-1", "C-9"], tiny_world / "data", tiny_world / "models", detector_kwargs=FAST)
    assert "C-9" in rp.skipped and list(rp.channels) == ["A-1", "B-1"]
    out = rp.step()
    assert rp.t == 1 and set(out) == {"A-1", "B-1"}
    for _ in range(49):
        out = rp.step()
    assert rp.t == 50
    assert set(out) == {"A-1"}  # B-1 ran out after 40 steps
    assert len(rp.history["A-1"]["value"]) == 50
    while not rp.done:
        rp.step()
    assert rp.t == 60
