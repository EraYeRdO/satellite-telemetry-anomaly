# Satellite Telemetry Anomaly Analysis

Real-time anomaly detection for spacecraft telemetry, built around what a satellite operator needs: few false alarms, the right channel, and a clear reason for every alarm.

Recorded telemetry from NASA's SMAP and MSL missions is replayed as a live stream. A per-channel LSTM forecaster predicts each next value; when telemetry moves away from what the model expected, a dynamic threshold raises an alarm with a severity score. An operator dashboard shows the stream, the alarms and why each one fired.

![Operator dashboard](docs/img/dashboard.png)

<details><summary>Live replay (GIF)</summary>

![Live replay](docs/img/demo.gif)

</details>

## Results

Event-wise scoring on all 81 SMAP/MSL channels (an anomaly counts once however long it is; no point-adjust). False alarms are per 10,000 time steps.

| Spacecraft | Detector | Precision | Recall | F1 | False alarms | per 10k steps |
| --- | --- | --- | --- | --- | --- | --- |
| SMAP | Isolation Forest | 0.15 | 0.60 | 0.24 | 1357 | 31.1 |
| SMAP | **LSTM** | **0.76** | 0.49 | **0.59** | **19** | **0.44** |
| MSL | Isolation Forest | 0.35 | 0.58 | 0.44 | 206 | 27.9 |
| MSL | **LSTM** | **0.44** | 0.33 | 0.38 | **18** | **2.44** |

The LSTM cuts false alarms by 10-70x, which is what makes alarms trustworthy for an operator. The cost is lower recall, most visibly on MSL, and later detection on SMAP. Full tables: [`results/`](results/).

On channel P-1 our LSTM reproduces NASA's original Telemanom model closely (test RMSE 0.228 vs 0.217).

### Validation on ESA data

The same two detectors, unchanged, on [ESA Anomalies Dataset](https://zenodo.org/records/12528696) Mission 1, channels 41-46 (the ESA-ADB lightweight subset). They are trained on 2000-01 to 2000-10, tested on 2007-2013, and resampled to 5-minute steps. Scoring uses the 575 labelled Anomaly and Rare Event events.

| Detector | Precision | Recall | F1 | False alarms | per channel-day |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest | 0.72 | 0.06 | 0.11 | 54 | 0.004 |
| **LSTM** | **0.95** | 0.03 | 0.06 | **2** | **0.000** |

The false-alarm result carries over: across six channels and seven years the LSTM raises 2 false alarms. Recall does not carry over. Both detectors miss more than 94% of the ESA events, so per-channel forecasting as used here does not transfer to this mission as it stands. Likely reasons:

- the coarse 5-minute grid hides short events;
- most labels are Rare Events rather than Anomalies;
- the training window is short;
- ESA events span several channels, while each channel is modelled on its own.

Full table: [`results/esa_mission1_lightweight.csv`](results/esa_mission1_lightweight.csv). To rerun it, unpack `ESA-Mission1.zip` into `data\esa\` and run `python scripts\run_esa.py` (about 2 hours on a laptop CPU, resumable).

## How it works

1. **Data:** NASA SMAP/MSL ([Hundman et al., 2018](https://arxiv.org/abs/1802.04431)). The labels file lists channel P-2 twice; duplicates are merged, giving 81 channels and 104 labelled events.
2. **Baseline:** Isolation Forest on rolling mean, spread and slope.
3. **LSTM forecaster:** reads the last 250 steps (telemetry plus command flags) and predicts the next 10 values.
4. **Errors and threshold:** smoothed prediction errors, a non-parametric dynamic threshold, run iteratively so one large anomaly does not hide a smaller one, then pruning of borderline alarms.
5. **Streaming:** the same model scores the stream step by step using only the past; the threshold is re-searched every 100 steps on the last 2,100.
6. **Dashboard:** live plots, alarms sorted by severity (peak error / threshold), and an expected-vs-observed view for each alarm.

## Run it (Windows)

```powershell
git clone https://github.com/EraYeRdO/satellite-telemetry-anomaly
cd satellite-telemetry-anomaly
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

Download the data (needs a free Kaggle account and API key in `%USERPROFILE%\.kaggle\kaggle.json`):

```powershell
kaggle datasets download -d patrickfleith/nasa-anomaly-detection-dataset-smap-msl -p data --unzip
```

The expected layout is `data\train\*.npy`, `data\test\*.npy` and `data\labeled_anomalies.csv`.

Then:

```powershell
python scripts\run_baseline.py      # about 30 seconds
python scripts\run_lstm.py          # 1-3 hours on a laptop CPU, resumable
python scripts\compare.py
streamlit run app\dashboard.py
```

## Project layout

| Path | What it holds |
| --- | --- |
| `src/sta/` | Data loading, metrics, features, detectors, streaming |
| `scripts/` | Batch runs and comparison |
| `app/dashboard.py` | Operator dashboard |
| `notebooks/` | Data exploration and a single-channel LSTM walkthrough |
| `docs/plans/` | Week-by-week implementation plans |
| `results/` | Committed result tables |

## Status

Work in progress. A first validation on the [ESA Anomaly Detection Benchmark](https://arxiv.org/abs/2406.17826) is done (above). Next: a write-up as an arXiv preprint.
