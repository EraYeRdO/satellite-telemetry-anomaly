# Week 5: Validation on ESA-ADB (Mission 1, lightweight subset) Implementation Plan

**Goal:** Run the Isolation Forest baseline and the LSTM detector, unchanged, on ESA Mission 1 channels 41-46 and report the same event-wise metrics, plus false alarms per day.
**Architecture:** A small loader reads ESA's per-channel pickles, resamples them with zero-order hold (as ESA does), and turns `labels.csv` time ranges into index events. A run script trains on an early period and tests on ESA's test period, with the same detectors as SMAP/MSL.
**Tech Stack:** Python 3.11, pandas, PyTorch (CPU), pytest.
**Spec:** [Project Plan](https://claude.ai/artifact/5cft3qcLxo1MAVdLA9kG9j), sections Data and Evaluation; [ESA-ADB paper](https://arxiv.org/abs/2406.17826), [ESA-ADB code](https://github.com/kplabs-pl/ESA-ADB).

## Global Constraints
- Data: ESA Anomalies Dataset, Mission 1, channels 41-46 (the "lightweight subset"). Raw files in `data/esa/ESA-Mission1/` (gitignored).
- Resampling: zero-order hold, as in ESA's preparation script. ESA uses 30 s; we expose `--rule` and pick the finest rule a laptop CPU can run in a few hours, stated in the results.
- Train period: from the start of the mission to ESA's "10 months" split (2000-11-01). Test period: after ESA's test split (2007-01-01). Train data is not guaranteed clean, as in ESA-ADB.
- Events scored: label categories "Anomaly" and "Rare Event"; communication gaps are not anomalies.
- LSTM training uses at most 20,000 evenly spaced windows per channel to stay CPU friendly; inference covers every test step.
- No change to the detectors' logic or hyperparameters versus SMAP/MSL.

## Review Focus
1. A label whose time range falls between two resampled steps must still become an event (at least one step long).
2. Labels outside the selected period are dropped; labels crossing the period edge are clipped.
3. Duplicate timestamps in a raw channel must not break resampling.
4. Monotonic counter channels (ESA channels 4-11) are differenced, as in ESA's script; channels 41-46 are not.
5. False alarms per day use the real resampling interval.

## File Structure
| File | Responsibility |
| --- | --- |
| `src/sta/esa.py` | `load_esa_channel`, `load_esa_events` |
| `src/sta/metrics.py` | add `false_alarms_per_day` |
| `src/sta/lstm_detector.py` | add `max_train_windows` |
| `scripts/run_esa.py` | Both detectors on channels 41-46, writes `results/esa_mission1_lightweight.csv` |

---

### Task 1: ESA loader
**Produces:** `load_esa_channel(mission_dir, channel, start, end, rule="5min") -> pd.Series` (DatetimeIndex, zero-order hold); `load_esa_events(mission_dir, channel, index, categories=("Anomaly", "Rare Event")) -> list[Event]` (positions in `index`).
- [ ] Tests on a synthetic mission folder: resampled length and values (ZOH); duplicate timestamps (Review Focus 3); a 10 s label inside one 5 min step becomes a 1-step event (Review Focus 1); clipping at the period edge (Review Focus 2); gaps category ignored; channels 4-11 differenced (Review Focus 4)
- [ ] Implement; commit

### Task 2: False alarms per day and capped training windows
**Produces:** `false_alarms_per_day(true, pred, n_steps, step_seconds) -> float`; `LSTMDetector(max_train_windows=20000)`
- [ ] Tests: 3 false alarms over 2 days of 5 min steps gives 1.5 (Review Focus 5); a fit on 50,000 windows trains on at most `max_train_windows`, validation still the last 20% in time
- [ ] Implement; commit

### Task 3: Run on channels 41-46
**Files:** `scripts/run_esa.py`; output `results/esa_mission1_lightweight.csv` (committed)
- [ ] For each channel: load train/test, fit both detectors on train, predict test, score; columns as SMAP/MSL plus `detector`, `false_alarms_per_day`, `rule`
- [ ] Print a summary per detector; resumable like `run_lstm.py`
- [ ] Verify on the laptop; commit the CSV

### Task 4: Write-up inputs
- [ ] Add the ESA table to the README Results section with the resampling rule and periods
- [ ] Note differences from ESA-ADB's official protocol (resampling, univariate-per-channel models, metric set) for the paper's limitations section
