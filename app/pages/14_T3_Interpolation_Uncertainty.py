"""Streamlit companion for iMPACT-Test 3: Spatial interpolation uncertainty."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools import interpolation_uncertainty as iu
from iMPACTools.spatial_interpolation import idw


@st.cache_data(show_spinner="Loading sample set...")
def _load(site: str):
    return iu.load_samples(ROOT / "Case_studies" / site, "K_factor")


def main() -> None:
    st.set_page_config(page_title="Test 3 · Interpolation uncertainty", page_icon="🎯", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("soil/K_factor.xlsx"))
    power = st.sidebar.slider("IDW power", 1.0, 4.0, 2.0, 0.5)
    keep_pct = st.sidebar.slider("Samples kept per draw (%)", 50, 95, 75, 5)
    repeats = st.sidebar.slider("Repeated subsets", 10, 50, 25, 5)
    data = _load(site)
    n = len(data.values)
    size = max(3, round(n * keep_pct / 100))
    rng = np.random.default_rng(42)
    stack = np.stack([
        idw(data.coords[idx], data.values[idx], data.xi, power=power)
        for idx in (rng.choice(n, size, replace=False) for _ in range(repeats))
    ])
    sd_map = iu.raster(data, stack.std(axis=0))
    mean_map = iu.raster(data, stack.mean(axis=0))

    st.title("Interpolation uncertainty")
    st.markdown("**How much does your K map move when a few samples change?** Drop random subsets of samples and map where the estimate wobbles most.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Samples per subset", f"{size} of {n}")
    m2.metric("Mean map SD", f"{np.nanmean(sd_map):.5f}")
    m3.metric("Max local SD", f"{np.nanmax(sd_map):.5f}")

    left, right = st.columns(2)
    with left:
        fm = go.Figure(go.Heatmap(z=np.round(mean_map, 4), colorscale="YlGn", colorbar=dict(title="Mean K", len=0.8)))
        fm.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fm.update_xaxes(visible=False)
        fm.update_layout(title="Mean K across subsets")
        st.plotly_chart(clean_plotly(fm, 370), use_container_width=True)
    with right:
        fs = go.Figure(go.Heatmap(z=np.round(sd_map, 5), colorscale="YlOrRd", colorbar=dict(title="SD", len=0.8)))
        fs.add_trace(go.Scatter(x=data.points[:, 1], y=data.points[:, 0], mode="markers", marker=dict(size=6, color=PALETTE["ink"]), hoverinfo="skip"))
        fs.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fs.update_xaxes(visible=False)
        fs.update_layout(title="Spread (SD) — dots show all samples")
        st.plotly_chart(clean_plotly(fs, 370), use_container_width=True)

    st.divider()
    render_checkpoint("Test 3")


if __name__ == "__main__":
    main()
