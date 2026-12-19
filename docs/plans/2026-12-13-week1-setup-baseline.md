# Week 1: Setup, Data and Baseline Implementation Plan

**Goal:** Load NASA SMAP/MSL, see the data, and score an Isolation Forest baseline with event-wise metrics on every channel.
**Architecture:** A small Python package `sta` (satellite telemetry anomaly) with one file per job: data loading, window features, metrics, baseline detector. A script runs the baseline over all channels and writes one results CSV. A notebook holds the first plots.
**Tech Stack:** Python 3.11, numpy, pandas, scikit-learn, matplotlib, pytest, Jupyter. CPU only.
**Spec:** [Project Plan](https://claude.ai/artifact/5cft3qcLxo1MAVdLA9kG9j), sections Data, Methods, Evaluation.

## Global Constraints
- Runs on Windows with CPU only; all paths built with `pathlib`, never hard-coded slashes.
- Repo name: `satellite-telemetry-anomaly`; package name: `sta`.
- Data lives in `data/` and is never committed (`.gitignore`).
- No point-adjust scoring anywhere. Metrics are event-wise.
- SMAP/MSL has no real timestamps, so false alarms are reported per 10,000 time steps (per day comes later with ESA-ADB).
- Each task fits one evening session (1-2 hours).

## File Structure
| File | Responsibility |
| --- | --- |
| `requirements.txt` | Pinned dependencies |
| `src/sta/data.py` | Read labels CSV and channel `.npy` files |
| `src/sta/metrics.py` | Mask to events, event-wise precision/recall/F1, latency, false alarm rate |
| `src/sta/features.py` | Rolling window features per channel |
| `src/sta/baseline.py` | Isolation Forest detector: fit, score, predict |
| `scripts/run_baseline.py` | Run baseline on all channels, write `results/baseline_smap_msl.csv` |
| `notebooks/01_eda.ipynb` | First look at channels and labelled anomalies |
| `tests/test_*.py` | One test file per module |

## Review Focus
1. A predicted alarm that overlaps two true events counts as detecting both, and is not a false positive.
2. Two predicted alarms inside the same true event count as one detection, not two.
3. An anomaly running to the last time step of the series still becomes a closed event `(start, end)`.
4. A flat channel (std = 0) must not produce NaN features or crash the detector.
5. Label indices refer to the **test** split only; loading them against train data is a bug.

---

### Task 0: Environment and repo skeleton
**Files:** Create `requirements.txt`, `.gitignore`, `src/sta/__init__.py`, `tests/test_smoke.py`, `README.md` (one paragraph)
- [ ] Step 1: Create a virtual environment: `py -3.11 -m venv .venv` then `.venv\Scripts\activate`
- [ ] Step 2: `pip install -r requirements.txt` (numpy, pandas, scikit-learn, matplotlib, pytest, jupyter, kaggle)
- [ ] Step 3: `tests/test_smoke.py::test_package_imports` asserts `import sta` works
- [ ] Step 4: Run `pytest`. Expect `1 passed`
- [ ] Step 5: First commit, push to GitHub

### Task 1: Download the data
**Files:** none in git; data goes to `data/train/*.npy`, `data/test/*.npy`, `data/labeled_anomalies.csv`
- [ ] Step 1: Create a Kaggle account and API key (`kaggle.json` in `%USERPROFILE%\.kaggle\`)
- [ ] Step 2: `kaggle datasets download -d patrickfleith/nasa-anomaly-detection-dataset-smap-msl`, unzip into `data/`
- [ ] Step 3: Download `labeled_anomalies.csv` from the [Telemanom repo](https://github.com/khundman/telemanom) into `data/`
- [ ] Step 4: Verify: `python -c "import pandas as pd; print(len(pd.read_csv('data/labeled_anomalies.csv')))"` prints `82` (81 unique channels; P-2 appears twice)

### Task 2: Data loading
**Files:** Create `src/sta/data.py`, `tests/test_data.py`
**Produces:** `load_labels(path: Path) -> pd.DataFrame` with columns `chan_id, spacecraft, events` where `events: list[tuple[int, int]]`; `load_channel(chan_id: str, split: Literal["train","test"], data_dir: Path) -> np.ndarray` of shape `(T, n_features)`, column 0 = telemetry value.
- [ ] Step 1: `test_load_labels_parses_sequences`: a tmp CSV row `"[[10, 20], [30, 35]]"` gives `events == [(10, 20), (30, 35)]`
- [ ] Step 2: `test_load_channel_shape`: a tmp `.npy` of shape `(100, 25)` loads with the same shape
- [ ] Step 3: Run, expect FAIL (`ModuleNotFoundError` / `ImportError`)
- [ ] Step 4: Implement (parse with `ast.literal_eval`, not `eval`)
- [ ] Step 5: Run, expect PASS; commit

### Task 3: First look at the data (notebook)
**Files:** Create `notebooks/01_eda.ipynb`
**Consumes:** `load_labels`, `load_channel`
- [ ] Step 1: Plot telemetry (column 0) for 3 channels, test split, with labelled events shaded
- [ ] Step 2: Table: channels per spacecraft, events per channel, event length min/median/max
- [ ] Step 3: Write 3 sentences in the notebook on what you see (useful later for the paper)
- [ ] Step 4: Verify: Kernel > Restart & Run All finishes with no errors; commit

### Task 4: Event-wise metrics
**Files:** Create `src/sta/metrics.py`, `tests/test_metrics.py`
**Produces:** `mask_to_events(mask: np.ndarray) -> list[tuple[int, int]]` (inclusive ends); `event_scores(true: list, pred: list) -> dict` with keys `precision, recall, f1, tp, fp, fn`; `detection_latency(true, pred) -> list[int | None]`; `false_alarms_per_10k(true, pred, n_steps: int) -> float`.
Rule: a true event is detected if any predicted event overlaps it; a predicted event is a false positive if it overlaps no true event.
- [ ] Step 1: `test_mask_to_events_open_end`: `[0,1,1,0,1]` gives `[(1,2),(4,4)]` (Review Focus 3)
- [ ] Step 2: `test_one_alarm_two_events`: true `[(0,5),(8,12)]`, pred `[(4,9)]` gives `tp=2, fp=0, recall=1.0` (Review Focus 1)
- [ ] Step 3: `test_two_alarms_one_event`: true `[(0,10)]`, pred `[(1,2),(5,6)]` gives `tp=1, fp=0` (Review Focus 2)
- [ ] Step 4: `test_false_alarm_rate`: 2 FP over 20,000 steps gives `1.0`
- [ ] Step 5: `test_latency`: true `[(10,20)]`, pred `[(13,15)]` gives `[3]`; undetected event gives `None`
- [ ] Step 6: Run, expect FAIL; implement; run, expect PASS; commit

### Task 5: Window features
**Files:** Create `src/sta/features.py`, `tests/test_features.py`
**Produces:** `window_features(x: np.ndarray, window: int = 30) -> np.ndarray` of shape `(len(x), 3)`: rolling mean, std, slope (least-squares over the window; shorter window at the start).
- [ ] Step 1: `test_shape`: `x` of length 100 gives shape `(100, 3)`
- [ ] Step 2: `test_flat_signal_no_nan`: constant `x` gives std 0, slope 0, no NaN (Review Focus 4)
- [ ] Step 3: `test_slope_of_ramp`: `x = arange(100)` gives slope 1.0 at the last row
- [ ] Step 4: Run, expect FAIL; implement with pandas `rolling`; run, expect PASS; commit

### Task 6: Isolation Forest baseline
**Files:** Create `src/sta/baseline.py`, `tests/test_baseline.py`
**Consumes:** `window_features`, `mask_to_events`
**Produces:** class `IsolationForestDetector(window=30, quantile=0.99, random_state=0)` with `fit(x_train)`, `score(x) -> np.ndarray` (higher = more anomalous), `predict(x) -> list[tuple[int,int]]` (threshold = train score at `quantile`).
- [ ] Step 1: `test_detects_injected_spike`: train on a clean sine (2,000 steps), test sine with +5 spike at 1,000-1,010; predicted events overlap `(1000, 1010)`
- [ ] Step 2: `test_deterministic`: same input and `random_state` give identical scores
- [ ] Step 3: Run, expect FAIL; implement; run, expect PASS; commit

### Task 7: Baseline run on all channels
**Files:** Create `scripts/run_baseline.py`; output `results/baseline_smap_msl.csv` (committed)
**Consumes:** everything above
- [ ] Step 1: For each channel: fit on train column 0, predict on test column 0, score against labels (Review Focus 5: labels against test only)
- [ ] Step 2: CSV columns: `chan_id, spacecraft, tp, fp, fn, precision, recall, f1, false_alarms_per_10k, mean_latency`, plus one `ALL` row per spacecraft (summed tp/fp/fn, then precision/recall/F1)
- [ ] Step 3: Verify: `python scripts/run_baseline.py` finishes, CSV has 81 channel rows (P-2 is listed twice in NASA's CSV and merged) + 2 summary rows
- [ ] Step 4: Commit. **Gate:** metrics pipeline scores the baseline end to end.
