"""Streamlit companion for iMPACT-Start 8: Topographic factor (LS)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools.dem_analysis import ls_factor
from iMPACTools.structural import quadratic_s
from iMPACTools.topography import load_terrain, uniform_plot


@st.cache_data(show_spinner="Loading terrain and flow accumulation...")
def _load_ls(site: str, routing: str, steepness: str):
    terrain = load_terrain(ROOT / "Case_studies" / site)
    L, S, LS = ls_factor(terrain.slope, terrain.counts[routing], terrain.dx)
    if steepness == "Quadratic S":
        S = quadratic_s(terrain.slope)
        LS = L * S
    return np.where(terrain.hills, LS, np.nan), terrain.hills


def main() -> None:
    st.set_page_config(page_title="Start 8 · Topographic factor", page_icon="📐", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/dem_catchment.tif"))
    routing = st.sidebar.radio("Flow routing", ["Dinf", "D8"], horizontal=True)
    steepness = st.sidebar.radio("Steepness equation", ["Piecewise S (RUSLE)", "Quadratic S"], horizontal=True)
    grade = st.sidebar.slider("Test plot slope (%)", 0.5, 35.0, 9.0, 0.5)
    length = st.sidebar.slider("Test plot length (m)", 5, 150, 45, 5)
    st.title("Topographic factor (LS)")
    st.markdown("**Steeper or longer — which multiplies erosion risk faster?** Compare your test plot with the standard RUSLE unit plot (22.13 m, 9% slope), then explore the orchard.")

    L, S, LS = uniform_plot(grade, length)
    m1, m2, m3 = st.columns(3)
    m1.metric("Length factor (L)", f"{L:.2f}")
    m2.metric("Steepness factor (S)", f"{S:.2f}")
    m3.metric("Combined LS", f"{LS:.2f}")

    left, right = st.columns([1.0, 1.2])
    with left:
        xs = np.linspace(1, 150, 120)
        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(x=xs, y=uniform_plot(9.0, xs)[2], mode="lines", name="Unit slope (9%)", line=dict(color=PALETTE["sand"], width=2.4, dash="dash")))
        fig_c.add_trace(go.Scatter(x=xs, y=uniform_plot(grade, xs)[2], mode="lines", name=f"Your slope ({grade:g}%)", line=dict(color=PALETTE["teal"], width=2.8)))
        fig_c.add_trace(go.Scatter(x=[length], y=[LS], mode="markers", name="Current plot", marker=dict(size=12, color=PALETTE["accent"], line=dict(color="white", width=1.4))))
        fig_c.update_layout(title="How LS grows with slope length", xaxis_title="Plot length (m)", yaxis_title="LS", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(clean_plotly(fig_c, 360), use_container_width=True)

    with right:
        ls_map, _ = _load_ls(site, routing, steepness)
        hi = float(np.nanpercentile(ls_map, 98))
        fig_m = go.Figure(
            go.Heatmap(
                z=np.round(ls_map, 2), colorscale="YlOrBr", zmin=0, zmax=hi,
                colorbar=dict(title="LS", len=0.82),
                hovertemplate="Row %{y}, Col %{x}<br>LS = %{z:.2f}<extra></extra>",
            )
        )
        fig_m.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fig_m.update_xaxes(visible=False)
        fig_m.update_layout(title=f"{site} · LS ({routing}, {steepness}) · mean {np.nanmean(ls_map):.2f}")
        st.plotly_chart(clean_plotly(fig_m, 360), use_container_width=True)

    st.divider()
    render_checkpoint("Start 8")


if __name__ == "__main__":
    main()
