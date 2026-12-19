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


def test_online_matches_offline_score():
    from sta.online import OnlineScorer

    det = LSTMDetector(seed=0, smoothing_span=10, **FAST).fit(_series())
    test = _series(150, seed=2)
    offline = det.score(test)
    scorer = OnlineScorer(det)
    online = np.array([scorer.step(x).e_s for x in test])
    assert np.allclose(online, offline, atol=1e-5)


def test_no_prediction_before_full_window():
    from sta.online import OnlineScorer

    det = LSTMDetector(seed=0, **FAST).fit(_series())
    scorer = OnlineScorer(det)
    results = [scorer.step(x) for x in _series(25, seed=3)]
    assert all(np.isnan(r.y_hat) and r.e_s == 0.0 for r in results[:20])
    assert not np.isnan(results[20].y_hat)
    assert scorer.t == 25
