import numpy as np
import torch

from sta.lstm import LSTMForecaster
from sta.sequences import make_windows


def test_output_shape():
    model = LSTMForecaster(n_features=25)
    out = model(torch.zeros(4, 250, 25))
    assert out.shape == (4, 10)


def test_can_overfit_small_sine():
    torch.manual_seed(0)
    t = np.arange(400, dtype=np.float32)
    X, y = make_windows(np.sin(2 * np.pi * t / 50), l_s=50, n_pred=10)
    X, y = torch.from_numpy(X[:32]), torch.from_numpy(y[:32])
    model = LSTMForecaster(n_features=1, hidden=32, layers=1, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(200):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(X), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.01


def _noisy_sine_windows(n=600, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float32)
    x = np.sin(2 * np.pi * t / 40) + 0.05 * rng.normal(size=n).astype(np.float32)
    return make_windows(x, l_s=30, n_pred=5)


SMALL = dict(hidden=16, layers=1, dropout=0.0)


def test_training_reduces_val_loss():
    from sta.lstm import train_forecaster

    X, y = _noisy_sine_windows()
    _, hist = train_forecaster(X, y, epochs=8, batch_size=32, seed=0, model_kwargs=SMALL)
    assert hist["val_loss"][-1] < hist["val_loss"][0]
    assert len(hist["train_loss"]) == len(hist["val_loss"]) <= 8


def test_same_seed_same_weights():
    from sta.lstm import train_forecaster

    X, y = _noisy_sine_windows()
    a, _ = train_forecaster(X, y, epochs=2, batch_size=32, seed=1, model_kwargs=SMALL)
    b, _ = train_forecaster(X, y, epochs=2, batch_size=32, seed=1, model_kwargs=SMALL)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_validation_is_last_fraction():
    from sta.lstm import train_forecaster

    X, y = _noisy_sine_windows()
    _, hist = train_forecaster(X, y, epochs=1, batch_size=32, val_frac=0.2, model_kwargs=SMALL)
    n_val = int(round(len(X) * 0.2))
    assert hist["val_start"] == len(X) - n_val


def test_early_stopping_stops():
    from sta.lstm import train_forecaster

    X, y = _noisy_sine_windows()
    _, hist = train_forecaster(X, y, epochs=100, batch_size=32, patience=1, model_kwargs=SMALL)
    assert len(hist["val_loss"]) < 100


class _LastValue(torch.nn.Module):
    """Dummy model: predicts the last seen telemetry value for every horizon step."""

    def forward(self, x):
        return x[:, -1, :1].repeat(1, 10)


def test_predict_series_alignment():
    from sta.lstm import predict_series

    x = np.arange(40, dtype=np.float32)[:, None]
    y_hat = predict_series(_LastValue(), x, l_s=5)
    assert y_hat.shape == (40,)
    assert np.isnan(y_hat[:5]).all()
    # prediction for step t comes from the window ending at t-1
    assert np.allclose(y_hat[5:], x[4:-1, 0])
