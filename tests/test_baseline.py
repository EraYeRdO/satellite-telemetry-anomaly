import numpy as np

from sta.baseline import IsolationForestDetector


def _sine(n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return np.sin(2 * np.pi * t / 100) + 0.05 * rng.normal(size=n)


def _overlaps(events, target):
    return any(s <= target[1] and target[0] <= e for s, e in events)


def test_detects_injected_spike():
    train, test = _sine(2000, 0), _sine(2000, 1)
    test[1000:1011] += 5
    det = IsolationForestDetector().fit(train)
    assert _overlaps(det.predict(test), (1000, 1010))


def test_detects_stuck_value():
    train, test = _sine(2000, 0), _sine(2000, 1)
    test[1200:1400] = -0.3  # stuck inside the normal range
    det = IsolationForestDetector().fit(train)
    assert _overlaps(det.predict(test), (1200, 1399))


def test_deterministic():
    train, test = _sine(1000, 0), _sine(500, 1)
    a = IsolationForestDetector(random_state=0).fit(train).score(test)
    b = IsolationForestDetector(random_state=0).fit(train).score(test)
    assert np.array_equal(a, b)


def test_score_length_matches_input():
    det = IsolationForestDetector().fit(_sine(500, 0))
    assert det.score(_sine(321, 1)).shape == (321,)
