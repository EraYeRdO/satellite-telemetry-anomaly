from pathlib import Path

import numpy as np
import pytest
import torch

from sta.lstm_detector import LSTMDetector
from sta.online import load_detector

FAST = dict(l_s=20, n_pred=5, epochs=2, batch_size=32, model_kwargs=dict(hidden=8, layers=1, dropout=0.0))


def _series(n=400, f=3, seed=0):
    return np.random.default_rng(seed).normal(size=(n, f)).astype(np.float32)


def test_save_then_load_gives_same_scores(tmp_path: Path):
    det = LSTMDetector(seed=0, **FAST).fit(_series())
    torch.save(det.model_.state_dict(), tmp_path / "X-1.pt")
    loaded = load_detector("X-1", n_features=3, models_dir=tmp_path, **FAST)
    test = _series(200, seed=1)
    assert np.allclose(det.score(test), loaded.score(test))


def test_missing_model_names_channel(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Z-9"):
        load_detector("Z-9", n_features=3, models_dir=tmp_path)
