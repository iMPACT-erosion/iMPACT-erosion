"""Streamlit companion for iMPACT-Explore 4: Bias correction of rainfall scenarios."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools import climate_loss as cl
from iMPACTools import rainfall_bias as rb


@st.cache_data(show_spinner="Loading paired 10-min rainfall series...")
def _load_pair():
    pair, _ = rb.load(ROOT, None)
    return pair


def main() -> None:
    st.set_page_config(page_title="Explore 4 · Bias correction", page_icon="🧪", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    exponent = st.sidebar.slider("Model intensity flattening (exponent)", 0.7, 1.0, 0.9, 0.05)
    smooth = st.sidebar.checkbox("Smooth hourly peaks", value=True)
    pair = _load_pair()
    ref_d = rb.daily(pair["reference_mm"])
    raw_ref = rb.daily(rb.model(pair["reference_mm"], exponent, smooth))
    raw_scen = rb.daily(rb.model(pair["scenario_mm"], exponent, smooth))

    cal = ref_d.index.year <= 2022
    val = ~cal
    fit = cl.fit_daily(ref_d[cal].to_numpy(), raw_ref[cal].to_numpy())
    mean_corr = raw_scen[val] * fit["factor"]
    mapped_corr = cl.map_daily(raw_scen[val].to_numpy(), fit)
    obs_val = rb.daily(pair["scenario_mm"])[val]

    st.title("Bias correction of rainfall scenarios")
    st.markdown("**Does fixing the average rainfall also fix the heaviest storms?** Compare simple mean scaling with empirical quantile mapping on unseen years (2023–2024).")

    q = 0.98
    m1, m2, m3 = st.columns(3)
    m1.metric("True 98th percentile", f"{np.quantile(obs_val, q):.1f} mm/d")
    m2.metric("Mean scaling (p98)", f"{np.quantile(mean_corr, q):.1f} mm/d")
    m3.metric("Quantile mapping (p98)", f"{np.quantile(mapped_corr, q):.1f} mm/d")

    qs = np.linspace(0.5, 0.995, 40)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=qs * 100, y=np.quantile(obs_val, qs), mode="lines", name="True scenario", line=dict(color=PALETTE["ink"], width=2.5)))
    fig.add_trace(go.Scatter(x=qs * 100, y=np.quantile(raw_scen[val], qs), mode="lines", name="Raw biased model", line=dict(color=PALETTE["accent"], dash="dash")))
    fig.add_trace(go.Scatter(x=qs * 100, y=np.quantile(mean_corr, qs), mode="lines", name="Mean scaling", line=dict(color=PALETTE["sand"], width=2.4)))
    fig.add_trace(go.Scatter(x=qs * 100, y=np.quantile(mapped_corr, qs), mode="lines", name="Quantile mapping", line=dict(color=PALETTE["teal"], width=2.6)))
    fig.update_layout(title="Unseen daily rainfall quantiles (2023–2024)", xaxis_title="Percentile (%)", yaxis_title="mm/day", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(clean_plotly(fig, 370), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 4")


if __name__ == "__main__":
    main()
