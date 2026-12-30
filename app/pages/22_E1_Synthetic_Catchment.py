"""Streamlit companion for iMPACT-Explore 1: Building a synthetic catchment."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import apply_theme, clean_plotly, render_checkpoint
from iMPACTools import synthetic_catchment as sc
from iMPACTools.dem_analysis import ls_factor


@st.cache_data(show_spinner="Generating synthetic valley...")
def _build(seed: int, relief: int, roughness: int):
    model = sc.build(seed=seed, relief=relief, roughness=roughness)
    _, _, ls = ls_factor(model.flow.slope, model.flow.multi, model.dx)
    return model, ls


def main() -> None:
    st.set_page_config(page_title="Explore 1 · Synthetic catchment", page_icon="🏔️", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    seed = st.sidebar.slider("Landscape seed", 1, 50, 12)
    relief = st.sidebar.slider("Valley relief (m)", 20, 160, 80, 10)
    rough = st.sidebar.slider("Roughness", 0, 15, 5, 1)
    upstream = st.sidebar.slider("Move outlet upstream (%)", 0, 80, 0, 5)
    model, ls = _build(seed, relief, rough)
    view = sc.select(model, upstream)
    ls_masked = np.where(view.mask, ls, np.nan)
    mean_ls = float(np.nanmean(ls_masked))

    st.title("Building a synthetic catchment")
    st.markdown("**Can two landscapes drain the same area and still have very different erosion risks?** Double the relief and watch `LS` jump while the drainage area stays fixed.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Drainage area", f"{view.area:.1f} ha")
    m2.metric("Mean LS", f"{mean_ls:.2f}")
    m3.metric("Max relief", f"{relief} m")

    left, right = st.columns(2)
    with left:
        fe = go.Figure(go.Heatmap(z=np.round(np.where(view.mask, model.flow.z, np.nan), 1), colorscale="earth", colorbar=dict(title="m", len=0.8)))
        fe.add_trace(go.Scatter(x=model.c[view.i:], y=model.r[view.i:], mode="lines", line=dict(color="#ff7a00", width=2.5), name="Main path"))
        fe.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fe.update_xaxes(visible=False)
        fe.update_layout(title="Synthetic elevation & catchment")
        st.plotly_chart(clean_plotly(fe, 380), use_container_width=True)
    with right:
        hi = float(np.nanpercentile(ls_masked, 98))
        fl = go.Figure(go.Heatmap(z=np.round(ls_masked, 2), colorscale="YlOrRd", zmin=0, zmax=hi, colorbar=dict(title="LS", len=0.8)))
        fl.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fl.update_xaxes(visible=False)
        fl.update_layout(title=f"LS factor (mean {mean_ls:.2f})")
        st.plotly_chart(clean_plotly(fl, 380), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 1")


if __name__ == "__main__":
    main()
