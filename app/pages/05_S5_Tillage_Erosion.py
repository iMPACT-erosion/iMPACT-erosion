"""Streamlit companion for iMPACT-Start 5: Tillage erosion."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools.drainage_lab import read_dem
from iMPACTools.tillage_erosion import redistribution


@st.cache_data(show_spinner="Loading DEM...")
def _load_dem(site: str):
    dem, _, dx = read_dem(ROOT / "Case_studies" / site, "topo/dem_catchment.tif")
    return dem, float(dx)


def build_tillage_map(loss: np.ndarray, site: str) -> go.Figure:
    lim = float(max(0.5, np.nanpercentile(np.abs(loss), 98)))
    fig = go.Figure(
        go.Heatmap(
            z=np.round(loss, 2),
            colorscale="RdBu_r",
            zmin=-lim,
            zmax=lim,
            colorbar=dict(title="t/ha/yr", len=0.82),
            hovertemplate="Row %{y}, Col %{x}<br>Net change: %{z:+.2f} t/ha/yr<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
    fig.update_xaxes(visible=False)
    fig.update_layout(title=f"{site} · tillage redistribution (red loses, blue gains)")
    return clean_plotly(fig, 400)


def main() -> None:
    st.set_page_config(page_title="Start 5 · Tillage erosion", page_icon="🚜", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/dem_catchment.tif"))
    depth = st.sidebar.slider("Working depth (m)", 0.05, 0.35, 0.15, 0.01)
    passes = st.sidebar.slider("Passes per year", 0, 5, 2)
    direction = st.sidebar.radio("Direction", ["Both axes", "East-west", "North-south"])
    dem, dx = _load_dem(site)
    k = depth * 1.5 * 1.0 * passes
    loss = redistribution(dem, dx, k, direction=direction)
    cell_ha = dx * dx / 10000.0
    erosion_t = float(np.nansum(np.where(loss > 0, loss, 0.0)) * cell_ha)
    depos_t = float(np.nansum(np.where(loss < 0, -loss, 0.0)) * cell_ha)

    st.title("Tillage erosion")
    st.markdown("**Can an orchard lose topsoil without exporting a single tonne?** Ploughing moves soil from convex crests (red) into concave hollows (blue) — keeping the field budget closed.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Removed from crests", f"{erosion_t:.1f} t/yr")
    m2.metric("Deposited in hollows", f"{depos_t:.1f} t/yr")
    m3.metric("Leaves the field", f"{abs(erosion_t - depos_t):.2f} t/yr")

    left, right = st.columns([1.0, 1.4])
    with left:
        middle = st.slider("Middle cell height (m)", 99.2, 100.8, 100.0, 0.1)
        prof = np.array([[101.0, middle, 99.0]])
        mid_loss = float(redistribution(prof, 5.0, max(k, 0.01))[0, 1])
        fig_p = go.Figure(go.Scatter(x=[0, 5, 10], y=[101.0, middle, 99.0], mode="lines+markers", line=dict(color=PALETTE["teal"], width=3), marker=dict(size=12, color=[PALETTE["ink"], PALETTE["source"] if mid_loss > 0 else PALETTE["sink"], PALETTE["ink"]])))
        fig_p.update_layout(title=f"3-cell slope · middle net = {mid_loss:+.1f} t/ha/yr", xaxis_title="Distance (m)", yaxis_title="Elevation (m)")
        st.plotly_chart(clean_plotly(fig_p, 300), use_container_width=True)
    with right:
        st.plotly_chart(build_tillage_map(loss, site), use_container_width=True)

    st.divider()
    render_checkpoint("Start 5")


if __name__ == "__main__":
    main()
