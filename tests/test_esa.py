from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sta.esa import load_esa_channel, load_esa_events


@pytest.fixture()
def mission(tmp_path: Path) -> Path:
    m = tmp_path / "ESA-Mission1"
    (m / "channels").mkdir(parents=True)
    # irregular samples, with one duplicate timestamp
    idx = pd.to_datetime(
        ["2000-01-01 00:00:00", "2000-01-01 00:07:00", "2000-01-01 00:07:00", "2000-01-01 00:16:00", "2000-01-01 00:31:00"]
    )
    pd.DataFrame({"channel_41": [1.0, 2.0, 2.5, 3.0, 4.0]}, index=idx).to_pickle(m / "channels" / "channel_41.zip")
    pd.DataFrame({"channel_5": [10.0, 12.0, 15.0, 15.0, 20.0]}, index=idx).to_pickle(m / "channels" / "channel_5.zip")
    pd.DataFrame(
        {
            "ID": ["id_1", "id_2", "id_3", "id_4"],
            "Channel": ["channel_41", "channel_41", "channel_41", "channel_42"],
            "StartTime": ["2000-01-01T00:11:00Z", "2000-01-01T00:20:00Z", "2000-01-01T00:28:00Z", "2000-01-01T00:10:00Z"],
            "EndTime": ["2000-01-01T00:11:10Z", "2000-01-01T00:24:00Z", "2000-01-01T01:30:00Z", "2000-01-01T00:20:00Z"],
        }
    ).to_csv(m / "labels.csv", index=False)
    pd.DataFrame(
        {"ID": ["id_1", "id_2", "id_3", "id_4"], "Category": ["Anomaly", "Communication Gap", "Rare Event", "Anomaly"]}
    ).to_csv(m / "anomaly_types.csv", index=False)
    return m


def test_zero_order_hold_resampling(mission):
    s = load_esa_channel(mission, "channel_41", "2000-01-01", "2000-01-01 00:30", rule="5min")
    assert list(s.index.strftime("%H:%M")) == ["00:00", "00:05", "00:10", "00:15", "00:20", "00:25", "00:30"]
    # last value at or before each step; the duplicate keeps its last value
    assert s.tolist() == [1.0, 1.0, 2.5, 2.5, 3.0, 3.0, 3.0]


def test_monotonic_counter_channels_are_differenced(mission):
    s = load_esa_channel(mission, "channel_5", "2000-01-01", "2000-01-01 00:30", rule="5min")
    # raw 10, 15 (duplicate kept last), 15, 20 -> differences 0, 5, 0, 5, then held on the grid
    assert s.tolist() == [0.0, 0.0, 5.0, 5.0, 0.0, 0.0, 0.0]  # the 00:31 sample is after the grid


def test_events_short_label_becomes_one_step(mission):
    s = load_esa_channel(mission, "channel_41", "2000-01-01", "2000-01-01 00:30", rule="5min")
    events = load_esa_events(mission, "channel_41", s.index)
    # id_1: 00:11:00-00:11:10 lies inside the 00:10 step -> one step
    assert (2, 2) in events


def test_events_gap_ignored_and_clipped_at_edge(mission):
    s = load_esa_channel(mission, "channel_41", "2000-01-01", "2000-01-01 00:30", rule="5min")
    events = load_esa_events(mission, "channel_41", s.index)
    assert events == [(2, 2), (5, 6)]  # gap id_2 dropped; id_3 clipped to the period end


def test_events_other_channel_not_mixed_in(mission):
    s = load_esa_channel(mission, "channel_41", "2000-01-01", "2000-01-01 00:30", rule="5min")
    assert (2, 4) not in load_esa_events(mission, "channel_41", s.index)


def test_end_defaults_to_last_sample(mission):
    s = load_esa_channel(mission, "channel_41", "2000-01-01", rule="5min")
    assert s.index[-1] == pd.Timestamp("2000-01-01 00:30")
    assert s.iloc[-1] == 3.0
