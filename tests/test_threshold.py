import numpy as np
import pytest

from sta.threshold import smooth_errors


def test_constant_stays_constant():
    assert np.allclose(smooth_errors(np.full(50, 0.3), span=10), 0.3)


def test_spike_is_spread_forward():
    e = np.zeros(100)
    e[50] = 1.0
    s = smooth_errors(e, span=10)
    assert s[49] == 0.0
    assert 0 < s[50] < 1.0
    assert 0 < s[55] < s[50]


def test_length_preserved_and_nan_start_kept_zero():
    e = np.concatenate([np.full(5, np.nan), np.ones(20)])
    s = smooth_errors(e, span=4)
    assert len(s) == 25
    assert np.all(s[:5] == 0.0)
    assert s[-1] == pytest.approx(1.0)


def test_threshold_between_noise_and_bump():
    from sta.threshold import find_threshold

    rng = np.random.default_rng(0)
    e = np.abs(rng.normal(0.1, 0.02, size=2000))
    e[1000:1050] = 1.0
    eps = find_threshold(e)
    noise_max = np.max(np.delete(e, np.arange(1000, 1050)))
    assert noise_max < eps < 1.0


def test_constant_errors_give_finite_threshold():
    from sta.threshold import find_threshold

    eps = find_threshold(np.full(500, 0.2))
    assert np.isfinite(eps)
    assert eps >= 0.2


def test_all_zero_errors():
    from sta.threshold import find_threshold

    assert np.isfinite(find_threshold(np.zeros(100)))


def _errors_with_bumps(bumps):
    e = np.full(1000, 0.1)
    e[100] = 0.5  # largest normal (non-anomalous) error
    for (s, end), height in bumps:
        e[s : end + 1] = height
    return e


def test_prune_drops_borderline_keeps_clear():
    from sta.threshold import prune

    e = _errors_with_bumps([((300, 310), 1.0), ((600, 610), 0.53)])
    kept = prune([(300, 310), (600, 610)], e, eps=0.52, p=0.13)
    assert kept == [(300, 310)]


def test_prune_keeps_all_clear_events():
    from sta.threshold import prune

    e = _errors_with_bumps([((300, 310), 2.0), ((600, 610), 1.0)])
    assert prune([(300, 310), (600, 610)], e, eps=0.6) == [(300, 310), (600, 610)]


def test_prune_empty():
    from sta.threshold import prune

    assert prune([], np.zeros(10), eps=1.0) == []


def test_severity_is_ratio_to_threshold():
    from sta.threshold import severity

    e = _errors_with_bumps([((300, 310), 1.0)])
    assert severity([(300, 310)], e, eps=0.5) == [pytest.approx(2.0)]
