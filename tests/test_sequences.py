import numpy as np

from sta.sequences import make_windows


def test_shapes_and_alignment():
    x = np.random.default_rng(0).normal(size=(300, 25))
    X, y = make_windows(x, l_s=250, n_pred=10)
    assert X.shape == (41, 250, 25)
    assert y.shape == (41, 10)
    assert np.allclose(X[0], x[0:250])
    assert np.allclose(y[0], x[250:260, 0])
    assert np.allclose(y[-1], x[290:300, 0])


def test_one_dimensional_input_is_one_feature():
    X, y = make_windows(np.arange(20.0), l_s=5, n_pred=2)
    assert X.shape == (14, 5, 1)
    assert y[0].tolist() == [5.0, 6.0]


def test_short_series_gives_no_windows():
    X, y = make_windows(np.zeros((100, 25)), l_s=250, n_pred=10)
    assert X.shape == (0, 250, 25)
    assert y.shape == (0, 10)
