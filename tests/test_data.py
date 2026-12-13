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


def test_load_labels_merges_duplicate_channels(tmp_path: Path):
    # NASA's CSV lists P-2 twice with overlapping events.
    csv = tmp_path / "labeled_anomalies.csv"
    csv.write_text(
        "chan_id,spacecraft,anomaly_sequences,class,num_values\n"
        'P-2,SMAP,"[[5350, 6575]]",[point],8209\n'
        'A-1,SMAP,"[[10, 20]]",[point],100\n'
        'P-2,SMAP,"[[5300, 6420], [7000, 7010]]","[point, point]",8209\n'
    )
    labels = load_labels(csv)
    assert list(labels.chan_id) == ["P-2", "A-1"]
    p2 = labels.set_index("chan_id").loc["P-2", "events"]
    assert p2 == [(5300, 6575), (7000, 7010)]
