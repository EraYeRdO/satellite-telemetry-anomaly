"""Operator dashboard: replay SMAP/MSL telemetry and watch the LSTM raise alarms.

Run from the repo root:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sta.data import load_labels
from sta.stream import Alarm, Replayer

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
DEFAULT_CHANNELS = ["M-6", "P-11", "S-1", "P-4", "E-7", "P-1"]
VIEW = 1500  # steps shown in each live plot

INK, STEEL, MIST, GRID = "#1B2733", "#2F5D86", "#9AA7B4", "#DDE2E7"
SEVERITY = [  # (lower bound, name, colour)
    (3.0, "Critical", "#B3261E"),
    (1.5, "Warning", "#D9642B"),
    (0.0, "Watch", "#C8901A"),
]


def severity_band(s: float) -> tuple[str, str]:
    for lo, name, colour in SEVERITY:
        if s >= lo:
            return name, colour
    return SEVERITY[-1][1], SEVERITY[-1][2]


st.set_page_config(page_title="Telemetry anomaly watch", layout="wide")
st.markdown(
    """<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
    html, body, [class*="css"], .stMarkdown, .stDataFrame { font-family: 'IBM Plex Sans', sans-serif; }
    .chip { display:inline-block; padding:4px 10px; margin:0 6px 6px 0; border-radius:6px;
            font-size:0.9rem; font-variant-numeric: tabular-nums; border:1px solid #C9D1D9; background:#FFFFFF; }
    .chip b { font-weight:600; }
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def labels_table() -> pd.DataFrame:
    return load_labels(DATA / "labeled_anomalies.csv").set_index("chan_id")


@st.cache_data
def trained_channels() -> list[str]:
    have = {p.stem for p in MODELS.glob("*.pt")}
    return [c for c in labels_table().index if c in have]


def new_replayer(channels: list[str]) -> Replayer:
    return Replayer(channels, DATA, MODELS)


# ---------- controls ----------
with st.sidebar:
    st.header("Replay")
    available = trained_channels()
    if not available:
        st.error("No trained models found in models/. Run `python scripts/run_lstm.py` first.")
        st.stop()
    chosen = st.multiselect(
        "Channels", available, default=[c for c in DEFAULT_CHANNELS if c in available] or available[:6]
    )
    steps_per_frame = st.slider("Speed (steps per refresh)", 1, 100, 20)
    show_labels = st.toggle("Show NASA anomaly labels", value=False, help="Evaluation mode: outline the ground-truth events.")
    c1, c2 = st.columns(2)
    # on_click runs before the rerun, so the label always matches the state and one click is enough
    c1.button(
        "Pause" if st.session_state.get("running") else "Start",
        key="start_pause",
        on_click=lambda: st.session_state.update(running=not st.session_state.get("running", False)),
        width="stretch",
    )
    reset = c2.button("Reset", width="stretch")
    jump = st.button("Skip ahead 500 steps", width="stretch")

if "replayer" not in st.session_state or reset or st.session_state.get("channels") != chosen:
    st.session_state.replayer = new_replayer(chosen)
    st.session_state.channels = chosen
    st.session_state.running = False

rp: Replayer = st.session_state.replayer
for chan, why in rp.skipped.items():
    st.warning(f"{chan} skipped: {why}")

if jump:
    for _ in range(500):
        if rp.done:
            break
        rp.step()
if st.session_state.running and not rp.done:
    for _ in range(steps_per_frame):
        if rp.done:
            break
        rp.step()

# ---------- header ----------
open_alarms = {a.chan_id: a for a in rp.log.open_alarms()}
longest = max((len(x) for x in rp.channels.values()), default=0)
nominal = len(rp.channels) - len(open_alarms)
st.title("Telemetry anomaly watch")
st.write(
    f"Replaying NASA SMAP/MSL test telemetry, step **{rp.t:,}** of {longest:,}. "
    f"**{nominal} of {len(rp.channels)}** channels nominal, {len(rp.log.alarms)} alarm(s) raised so far."
)
chips = []
for chan in rp.channels:
    a = open_alarms.get(chan)
    if a is None:
        chips.append(f"<span class='chip'><b>{chan}</b> nominal</span>")
    else:
        name, colour = severity_band(a.severity)
        chips.append(
            f"<span class='chip' style='border-color:{colour};color:{colour}'><b>{chan}</b> {name} · {a.severity:.1f}x</span>"
        )
st.markdown("".join(chips), unsafe_allow_html=True)


# ---------- plots ----------
def channel_figure(chan: str) -> go.Figure:
    h = rp.history[chan]
    n = len(h["value"])
    lo = max(0, n - VIEW)
    x = np.arange(lo, n)
    fig = go.Figure()
    for a in rp.log.alarms:
        if a.chan_id != chan:
            continue
        end = a.end if a.end is not None else n - 1
        if end < lo:
            continue
        _, colour = severity_band(a.severity)
        fig.add_vrect(x0=max(a.start, lo), x1=end, fillcolor=colour, opacity=0.18, line_width=0)
    if show_labels and chan in labels_table().index:
        for s, e in labels_table().loc[chan, "events"]:
            if e >= lo and s < n:
                fig.add_vrect(x0=max(s, lo), x1=min(e, n - 1), line=dict(color=INK, width=1, dash="dot"), fillcolor="rgba(0,0,0,0)")
    fig.add_trace(go.Scatter(x=x, y=h["value"][lo:], name="telemetry", line=dict(color=STEEL, width=1.4)))
    fig.add_trace(go.Scatter(x=x, y=h["y_hat"][lo:], name="LSTM expected", line=dict(color=MIST, width=1.2, dash="dot")))
    fig.update_layout(
        height=210,
        margin=dict(l=8, r=8, t=30, b=8),
        title=dict(text=chan, x=0.01, font=dict(size=14, color=INK)),
        showlegend=False,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
        xaxis=dict(gridcolor=GRID, zeroline=False, range=[lo, max(n - 1, lo + VIEW)]),
        yaxis=dict(gridcolor=GRID, zeroline=False),
        font=dict(family="IBM Plex Sans, sans-serif", color=INK),
    )
    return fig


left, right = st.columns([3, 2], gap="large")
with left:
    st.caption("Solid line: telemetry. Dotted line: what the LSTM expected. Shaded bands: alarms, coloured by severity.")
    for chan in rp.channels:
        st.plotly_chart(channel_figure(chan), width="stretch", config={"displayModeBar": False}, key=f"plot-{chan}")

# ---------- alarms ----------
with right:
    st.subheader("Alarms by severity")
    alarms: list[Alarm] = rp.log.by_severity()
    if not alarms:
        st.write("No alarms yet. Press Start in the sidebar, or skip ahead to move through the stream faster.")
    else:
        rows = [
            {
                "Severity": f"{severity_band(a.severity)[0]} {a.severity:.1f}x",
                "Channel": a.chan_id,
                "Start": a.start,
                "End": "open" if a.is_open else str(a.end),
                "Length": (rp.t - 1 if a.is_open else a.end) - a.start + 1,
            }
            for a in alarms
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=min(35 * (len(rows) + 1) + 3, 320))

        pick = st.selectbox(
            "Look at an alarm",
            range(len(alarms)),
            format_func=lambda i: f"{alarms[i].chan_id} from step {alarms[i].start} ({alarms[i].severity:.1f}x)",
        )
        a = alarms[pick]
        h = rp.history[a.chan_id]
        end = a.end if a.end is not None else len(h["value"]) - 1
        lo, hi = max(0, a.start - 300), min(len(h["value"]), end + 300)
        xs = np.arange(lo, hi)
        name, colour = severity_band(a.severity)
        detail = go.Figure()
        detail.add_vrect(x0=a.start, x1=end, fillcolor=colour, opacity=0.18, line_width=0)
        detail.add_trace(go.Scatter(x=xs, y=h["value"][lo:hi], name="observed", line=dict(color=STEEL, width=1.6)))
        detail.add_trace(go.Scatter(x=xs, y=h["y_hat"][lo:hi], name="expected", line=dict(color=MIST, width=1.4, dash="dot")))
        detail.update_layout(
            height=260, margin=dict(l=8, r=8, t=10, b=8), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
            legend=dict(orientation="h", y=1.08, x=0), xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID),
            font=dict(family="IBM Plex Sans, sans-serif", color=INK),
        )
        st.plotly_chart(detail, width="stretch", config={"displayModeBar": False}, key="detail")
        status = "still open" if a.is_open else f"closed at step {a.end}"
        st.markdown(
            f"**{name}.** On **{a.chan_id}**, telemetry moved away from what the model expected from step "
            f"{a.start} ({status}). The smoothed prediction error peaked at **{a.peak:.3f}**, "
            f"**{a.severity:.1f} times** this channel's current threshold of {a.threshold:.3f}."
        )

if st.session_state.running and not rp.done:
    time.sleep(0.05)
    st.rerun()
elif rp.done and rp.channels:
    st.success("Replay finished. Press Reset to start again.")
