# Satellite Telemetry Anomaly Analysis

Real-time anomaly detection for satellite telemetry. Recorded telemetry from NASA SMAP/MSL is replayed as a live stream, scored by an Isolation Forest baseline and an LSTM forecaster, and shown on an operator dashboard that says which channel is anomalous, how severe it is, and why it was flagged. Results are validated on the ESA Anomaly Detection Benchmark (ESA-ADB) with event-wise, operator-focused metrics.

## Quick start (Windows)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

Status: work in progress.
