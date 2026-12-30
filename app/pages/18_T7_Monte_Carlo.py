"""Streamlit companion for iMPACT-Test 7: Joint Monte Carlo simulations."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools import joint_monte_carlo as jmc
from iMPACTools.catchment_maps import load_rusle_maps


@st.cache_data(show_spinner="Preparing 8 RUSLE formulations...")
def _load_ensemble(site: str):
    maps = load_rusle_maps(ROOT / "Case_studies" / site)
    return jmc.load(ROOT, site, maps, None)


def main() -> None:
    st.set_page_config(page_title="Test 7 · Monte Carlo", page_icon="🎲", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/LS_factor.tif"))
    n_draws = st.sidebar.slider("Monte Carlo draws", 500, 5000, 2000, 500)
    threshold = st.sidebar.slider("Exceedance threshold (t/ha/yr)", 10, 120, 70, 5)
    c_spread = st.sidebar.slider("C uncertainty (±%)", 0, 80, 50, 5)
    data = _load_ensemble(site)
    sim = jmc.simulate(data, n=n_draws, seed=42, distribution="Uniform", threshold=threshold, C=c_spread)
    shares = 100.0 * sim.parts / max(sim.parts.sum(), 1e-12)

    st.title("Monte Carlo simulations")
    st.markdown("**Which matters more — uncertain parameters or choosing different equations?** Cross the same parameter draws across all eight Start 10 RUSLE formulations.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Equation share", f"{shares[0]:.0f}%")
    m2.metric("Parameter share", f"{shares[1]:.0f}%")
    m3.metric("Interaction share", f"{shares[2]:.0f}%")

    left, right = st.columns([1.25, 1.0])
    with left:
        s = sim.summary
        fig = go.Figure()
        for i, row in enumerate(s.itertuples()):
            fig.add_trace(
                go.Scatter(
                    x=[row.p05, row.p95], y=[row.Index, row.Index], mode="lines",
                    line=dict(color=PALETTE["teal"], width=7), showlegend=False, hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[row.median], y=[row.Index], mode="markers",
                    marker=dict(size=10, color=PALETTE["accent"], line=dict(color="white", width=1)),
                    showlegend=False,
                    hovertemplate=f"<b>{row.Index}</b><br>Median: {row.median:.1f}<br>90% range: {row.p05:.1f}–{row.p95:.1f}<extra></extra>",
                )
            )
        fig.add_vline(x=threshold, line_dash="dash", line_color="#94a3b8")
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title="Median and 90% range across 8 formulations", xaxis_title="Mean loss (t/ha/yr)")
        st.plotly_chart(clean_plotly(fig, 360), use_container_width=True)

    with right:
        vb = go.Figure(
            go.Bar(
                y=["Equations", "Parameters", "Interaction"], x=shares, orientation="h",
                marker_color=[PALETTE["outlet"], PALETTE["teal"], PALETTE["accent"]],
                text=[f"{v:.1f}%" for v in shares], textposition="outside",
            )
        )
        vb.update_xaxes(range=[0, 115], title="Share of joint variance (%)")
        vb.update_yaxes(autorange="reversed")
        vb.update_layout(title="Where total variance comes from")
        st.plotly_chart(clean_plotly(vb, 360), use_container_width=True)

    st.divider()
    render_checkpoint("Test 7")


if __name__ == "__main__":
    main()
