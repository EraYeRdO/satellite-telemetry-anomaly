import numpy as np
import pytest

from sta.features import window_features


def test_shape():
    assert window_features(np.random.rand(100)).shape == (100, 3)


def test_flat_signal_no_nan():
    f = window_features(np.full(100, 0.7), window=30)
    assert not np.isnan(f).any()
    assert np.allclose(f[:, 0], 0.7)
    assert np.allclose(f[:, 1], 0.0)
    assert np.allclose(f[:, 2], 0.0)


def test_slope_of_ramp():
    f = window_features(np.arange(100, dtype=float), window=30)
    assert f[-1, 2] == pytest.approx(1.0)
    assert f[0, 2] == 0.0  # single point: no slope


def test_stuck_value_drops_std():
    # A noisy signal that gets "stuck" (like P-1) should show std near zero there.
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    x[300:] = -0.8
    f = window_features(x, window=30)
    assert f[200, 1] > 0.5
    assert f[400, 1] == pytest.approx(0.0, abs=1e-9)
