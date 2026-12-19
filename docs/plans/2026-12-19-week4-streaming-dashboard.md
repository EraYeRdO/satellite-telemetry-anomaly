# Week 4: Streaming Simulation and Operator Dashboard Implementation Plan

**Goal:** A Streamlit app that replays SMAP/MSL test telemetry as a live stream, scores it step by step with the trained LSTMs, and shows an operator which channel is anomalous, how severe it is, and why.
**Architecture:** `OnlineScorer` turns one channel's trained LSTM into a step-by-step scorer (prediction, smoothed error, alarm). Thresholds are re-searched every 100 steps on the last 2,100 errors, so the stream never looks ahead. A `Replayer` feeds several channels in lock-step; an `AlarmLog` opens and closes alarm events. The dashboard only reads from these.
**Tech Stack:** Python 3.11, PyTorch (CPU), Streamlit, Plotly, pytest.
**Spec:** [Project Plan](https://claude.ai/artifact/5cft3qcLxo1MAVdLA9kG9j), section System.

## Global Constraints
- Uses the weights in `models/<chan>.pt` from `scripts/run_lstm.py`; no training in the app.
- No look-ahead: at step t the app uses only steps <= t.
- One command starts it: `streamlit run app/dashboard.py`.
- Runs smoothly with 6 channels at 20+ steps per second on a laptop CPU.
- Severity = peak smoothed error / threshold, same as offline.

## Review Focus
1. Online smoothed error must equal the offline `LSTMDetector.score` on the same series.
2. Before a channel has `l_s` steps, no prediction and no alarm.
3. An alarm still open when the replay ends is shown as open, not dropped.
4. Pausing and changing speed must not skip or repeat steps.
5. A channel without a saved model is skipped with a clear message, not a crash.

## File Structure
| File | Responsibility |
| --- | --- |
| `src/sta/online.py` | `load_detector`, `OnlineScorer`, `OnlineThreshold` |
| `src/sta/stream.py` | `Replayer` (multi-channel, lock-step), `AlarmLog`, `Alarm` dataclass |
| `app/dashboard.py` | Streamlit UI: controls, live channel plots, alarm list, alarm detail |
| `tests/test_online.py`, `tests/test_stream.py` | Tests |

---

### Task 1: Load a trained detector
**Produces:** `load_detector(chan_id: str, n_features: int, models_dir: Path = Path("models")) -> LSTMDetector` (weights loaded, eval mode); `FileNotFoundError` naming the channel when missing (Review Focus 5).
- [ ] Tests: save then load gives identical predictions; missing file raises with the channel id in the message
- [ ] Implement; add `streamlit`, `plotly` to `requirements.txt`; commit

### Task 2: Online scorer
**Produces:** `OnlineScorer(detector)` with `step(x_t: np.ndarray) -> StepResult(y_hat, error, e_s)`; keeps a buffer of the last `l_s` steps and the EWMA state.
- [ ] Tests: running a series through `step` gives `e_s` equal to `detector.score` (Review Focus 1); first `l_s` steps give `y_hat = nan`, `e_s = 0` (Review Focus 2)
- [ ] Implement; commit

### Task 3: Online threshold
**Produces:** `OnlineThreshold(window=2100, refresh=100, min_history=500)` with `update(e_s_t) -> tuple[bool, float]` (above threshold?, current threshold)
- [ ] Tests: injected spike in a synthetic error stream is flagged; before `min_history` nothing is flagged; threshold changes only every `refresh` steps
- [ ] Implement with `find_threshold` on the last `window` errors; commit

### Task 4: Replayer and alarm log
**Produces:** `Replayer(chan_ids, data_dir, models_dir)` with `step() -> dict[chan_id, StepResult & alarm flag]`, `t`, `done`; `AlarmLog.update(chan_id, t, flagged, e_s, eps)`; `Alarm(chan_id, start, end | None, peak, severity)`
- [ ] Tests: alarm opens on first flagged step, closes on first unflagged step; an alarm open at the end stays `end=None` (Review Focus 3); steps advance by exactly one per call (Review Focus 4)
- [ ] Implement; commit

### Task 5: Dashboard
**Files:** `app/dashboard.py`
- [ ] Sidebar: channel picker (default: 6 channels with labelled anomalies from both spacecraft), speed slider, Start / Pause / Reset
- [ ] Main: one live plot per channel (telemetry, LSTM prediction, alarm bands; optional NASA label bands for evaluation mode)
- [ ] Alarm list sorted by severity, colour by severity band (1-1.5, 1.5-3, >3)
- [ ] Alarm detail: expected vs observed around the alarm, peak error, threshold, severity
- [ ] Verify by hand: `streamlit run app/dashboard.py`; replay P-1 and see the stuck-value alarms appear; commit

### Task 6: Demo assets
- [ ] Screenshot and a short screen recording (GIF) of the dashboard for the README
- [ ] README: how to run, what the operator sees, the results table
