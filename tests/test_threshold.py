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
