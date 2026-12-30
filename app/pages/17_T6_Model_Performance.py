"""Streamlit companion for iMPACT-Test 6: Model performance evaluation."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, apply_theme, clean_plotly, render_checkpoint

OBS = np.array([18.0, 24.0, 36.0, 22.0, 14.0, 52.0, 31.0, 26.0, 42.0, 15.0, 29.0, 21.0])
NOISE = np.random.default_rng(42).normal(size=len(OBS))
NOISE = (NOISE - NOISE.mean()) / NOISE.std()

PRESETS = {
    "Perfect": (1.0, 0.0, 0.0, False),
    "Double (bias!)": (2.0, 0.0, 0.0, False),
    "+6 every year": (1.0, 6.0, 0.0, False),
    "Late peak": (1.0, 0.0, 0.0, True),
    "Noisy": (1.0, 0.0, 6.0, False),
}


def main() -> None:
    st.set_page_config(page_title="Test 6 · Model performance", page_icon="📊", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    preset = st.sidebar.radio("Quick preset", list(PRESETS))
    p_mult, p_off, p_sd, p_shift = PRESETS[preset]
    mult = st.sidebar.slider("Multiplier", 0.2, 2.0, p_mult, 0.1)
    offset = st.sidebar.slider("Offset (t/ha/yr)", -10.0, 20.0, p_off, 1.0)
    sd = st.sidebar.slider("Noise SD", 0.0, 12.0, p_sd, 1.0)
    late = st.sidebar.checkbox("Shift peak one year later", value=p_shift)
    pred = np.maximum(0.0, mult * OBS + offset + sd * NOISE)
    if late:
        peak = int(OBS.argmax())
        pred[[peak, peak + 1]] = pred[[peak + 1, peak]]

    err = pred - OBS
    bias = float(err.mean())
    rmse = float(np.sqrt(np.mean(err**2)))
    corr = float(np.corrcoef(OBS, pred)[0, 1]) if pred.std() > 0 else np.nan
    nse = float(1.0 - np.sum(err**2) / np.sum((OBS - OBS.mean()) ** 2))

    st.title("Model performance evaluation")
    st.markdown("**Can a model have a correlation of 1.0 and still be wildly wrong?** Try **+6 every year** or **Double** and watch correlation stay at 1.00 while Bias and RMSE jump.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Correlation (r)", f"{corr:.2f}" if np.isfinite(corr) else "—")
    m2.metric("Bias", f"{bias:+.1f}")
    m3.metric("RMSE", f"{rmse:.1f}")
    m4.metric("NSE", f"{nse:.2f}")

    left, right = st.columns([1.25, 1.0])
    with left:
        yrs = np.arange(1, len(OBS) + 1)
        fl = go.Figure()
        fl.add_trace(go.Scatter(x=yrs, y=OBS, mode="lines+markers", name="Observed", line=dict(color=PALETTE["teal"], width=2.8)))
        fl.add_trace(go.Scatter(x=yrs, y=pred, mode="lines+markers", name="Predicted", line=dict(color=PALETTE["accent"], width=2.6, dash="dash")))
        fl.update_layout(title="Observed vs predicted sequence", xaxis_title="Year", yaxis_title="t/ha/yr", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(clean_plotly(fl, 350), use_container_width=True)
    with right:
        hi = float(max(OBS.max(), pred.max())) * 1.08
        fs = go.Figure()
        fs.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(color="grey", dash="dash"), name="1:1"))
        fs.add_trace(go.Scatter(x=OBS, y=pred, mode="markers", marker=dict(size=10, color=PALETTE["outlet"]), name="Points"))
        fs.update_layout(title="1:1 check", xaxis_title="Observed", yaxis_title="Predicted", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(clean_plotly(fs, 350), use_container_width=True)

    st.divider()
    render_checkpoint("Test 6")


if __name__ == "__main__":
    main()
