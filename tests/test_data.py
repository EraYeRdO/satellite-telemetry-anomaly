from pathlib import Path

import numpy as np

from sta.data import load_channel, load_labels


def test_load_labels_parses_sequences(tmp_path: Path):
    csv = tmp_path / "labeled_anomalies.csv"
    csv.write_text(
        "chan_id,spacecraft,anomaly_sequences,class,num_values\n"
        'P-1,SMAP,"[[10, 20], [30, 35]]","[contextual, point]",100\n'
    )
    labels = load_labels(csv)
    assert list(labels.columns) == ["chan_id", "spacecraft", "events", "num_values"]
    assert labels.loc[0, "events"] == [(10, 20), (30, 35)]
    assert labels.loc[0, "spacecraft"] == "SMAP"


def test_load_channel_shape(tmp_path: Path):
    (tmp_path / "test").mkdir()
    np.save(tmp_path / "test" / "P-1.npy", np.zeros((100, 25)))
    x = load_channel("P-1", "test", tmp_path)
    assert x.shape == (100, 25)


def test_load_channel_rejects_bad_split(tmp_path: Path):
    import pytest

    with pytest.raises(ValueError):
        load_channel("P-1", "validation", tmp_path)
