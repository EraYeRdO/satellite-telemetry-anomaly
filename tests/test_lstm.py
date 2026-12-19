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
