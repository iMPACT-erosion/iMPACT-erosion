"""Streamlit companion for iMPACT-Test 1: Optimized soil sampling."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import ks_2samp

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools import sampling_design as sd


@st.cache_data(show_spinner="Loading terrain covariates...")
def _load_data(site: str):
    return sd.load(ROOT / "Case_studies" / site)


def _design_indices(data, method: str, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = len(data.X)
    if method == "Random":
        return rng.choice(N, n, replace=False)
    if method == "Grid":
        return sd.regular_grid(data, n)
    if method == "Stratified":
        labels = sd.joint_classes(data.X, 4)
        return sd.stratified(labels, n, rng)
    # Fast seeded cLHS proxy using quantile strata on slope & log-flow
    best_idx, best_score = None, np.inf
    edges = [np.quantile(data.X[:, j], np.linspace(0, 1, n + 1)) for j in range(2)]
    for _ in range(180):
        cand = rng.choice(N, n, replace=False)
        score = 0.0
        for j in range(2):
            counts, _ = np.histogram(data.X[cand, j], bins=edges[j])
            score += float(np.sum((counts - 1) ** 2))
        if score < best_score:
            best_score, best_idx = score, cand
    return best_idx


def main() -> None:
    st.set_page_config(page_title="Test 1 · Soil sampling", page_icon="📍", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/dem_catchment.tif"))
    method = st.sidebar.radio("Sampling design", sd.METHODS)
    n = st.sidebar.slider("Sample budget", 8, 60, 24, 2)
    seed = st.sidebar.slider("Random seed", 1, 50, 42)
    data = _load_data(site)
    idx = _design_indices(data, method, n, seed)
    ks_slope = float(ks_2samp(data.X[:, 0], data.X[idx, 0]).statistic)
    ks_flow = float(ks_2samp(data.X[:, 1], data.X[idx, 1]).statistic)

    st.title("Optimized soil sampling")
    st.markdown("**Where should you take a fixed number of soil cores?** Compare four designs on the same orchard and check how well they represent steep and wet terrain.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Samples", f"{n}", f"{data.area / n:.2f} ha / sample", delta_color="off")
    m2.metric("Slope mismatch (KS)", f"{ks_slope:.2f}", "lower = better", delta_color="off")
    m3.metric("Flow mismatch (KS)", f"{ks_flow:.2f}", "lower = better", delta_color="off")

    left, right = st.columns([1.2, 1.0])
    with left:
        fig = go.Figure(go.Heatmap(z=np.round(data.dem, 1), colorscale="Tealgrn", showscale=False, hoverinfo="skip"))
        fig.add_trace(
            go.Scatter(
                x=data.cols[idx], y=data.rows[idx], mode="markers", name=method,
                marker=dict(size=10, color=PALETTE["accent"], line=dict(color="white", width=1.2)),
                customdata=data.X[idx],
                hovertemplate="Slope: %{customdata[0]:.1f}%<br>log(1+D8): %{customdata[1]:.2f}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fig.update_xaxes(visible=False)
        fig.update_layout(title=f"{site} · {method} ({n} points)")
        st.plotly_chart(clean_plotly(fig, 380), use_container_width=True)

    with right:
        hf = go.Figure()
        hf.add_trace(go.Histogram(x=data.X[:, 0], histnorm="probability density", name="Full orchard", marker_color="rgba(13,115,103,0.40)", nbinsx=24))
        hf.add_trace(go.Histogram(x=data.X[idx, 0], histnorm="probability density", name=method, marker_color="rgba(207,90,32,0.65)", nbinsx=12))
        hf.update_layout(barmode="overlay", title="Slope distribution: sample vs orchard", xaxis_title="Slope (%)", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(clean_plotly(hf, 380), use_container_width=True)

    st.divider()
    render_checkpoint("Test 1")


if __name__ == "__main__":
    main()
