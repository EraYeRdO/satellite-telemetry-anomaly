import numpy as np
import pytest

from sta.lstm_detector import LSTMDetector

FAST = dict(l_s=40, n_pred=5, epochs=30, batch_size=32, patience=5, smoothing_span=20,
            model_kwargs=dict(hidden=32, layers=1, dropout=0.0))


def _sine(n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (np.sin(2 * np.pi * t / 40) + 0.03 * rng.normal(size=n)).astype(np.float32)[:, None]


def _overlaps(events, target):
    return any(s <= target[1] and target[0] <= e for s, e in events)


@pytest.fixture(scope="module")
def fitted():
    return LSTMDetector(seed=0, **FAST).fit(_sine(1500, 0))


def test_score_aligned_with_input(fitted):
    s = fitted.score(_sine(400, 1))
    assert s.shape == (400,)
    assert np.all(s[:40] == 0.0)


def test_detects_spike_and_stuck(fitted):
    test = _sine(1500, 1)
    test[500:510, 0] += 3.0
    test[1000:1150, 0] = -0.3
    events = fitted.predict(test)
    assert _overlaps(events, (500, 520))  # spike, allowing a few steps of delay
    assert _overlaps(events, (1000, 1149))
    assert len(fitted.severities_) == len(events)
    assert all(v >= 1.0 for v in fitted.severities_)


def test_short_series_no_crash(fitted):
    assert fitted.predict(_sine(20, 2)) == []


def test_deterministic():
    a = LSTMDetector(seed=3, **{**FAST, "epochs": 2}).fit(_sine(600, 0)).score(_sine(200, 1))
    b = LSTMDetector(seed=3, **{**FAST, "epochs": 2}).fit(_sine(600, 0)).score(_sine(200, 1))
    assert np.array_equal(a, b)


def test_clean_series_raises_no_alarm(fitted):
    assert fitted.predict(_sine(1500, 2)) == []


def test_max_train_windows_caps_training(monkeypatch):
    import sta.lstm_detector as mod

    seen = {}
    real = mod.train_forecaster

    def spy(X, y, **kw):
        seen["n"] = len(X)
        seen["first"], seen["last"] = X[0, 0, 0], X[-1, 0, 0]
        return real(X, y, **kw)

    monkeypatch.setattr(mod, "train_forecaster", spy)
    x = np.arange(3000, dtype=np.float32)[:, None] / 3000
    LSTMDetector(seed=0, max_train_windows=500, **{**FAST, "epochs": 1}).fit(x)
    assert seen["n"] == 500
    assert seen["first"] == x[0, 0]  # evenly spaced from start to end, time order kept
    assert seen["last"] > 0.9
