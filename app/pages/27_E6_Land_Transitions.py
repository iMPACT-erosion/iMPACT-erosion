"""Streamlit companion for iMPACT-Explore 6: Land use and cover transitions."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools import land_transition as lt


@st.cache_data(show_spinner="Loading Montefrío land-use baseline...")
def _load():
    return lt.load(ROOT, None)


def main() -> None:
    st.set_page_config(page_title="Explore 6 · Land transitions", page_icon="🌾", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    place = st.sidebar.radio("Where to apply cover?", lt.PLACES)
    area_pct = st.sidebar.slider("Area treated (%)", 5, 60, 20, 5)
    c_cut = st.sidebar.slider("Local C reduction during cover (%)", 10, 90, 50, 5)
    base, months = _load()
    mask, _ = lt.allocate(base, place, area_pct, 50, 50)
    new_map = np.where(mask, base.A * (1.0 - c_cut / 100.0), base.A)
    tot_b = float(np.nansum(base.A) * base.ha)
    tot_n = float(np.nansum(new_map) * base.ha)
    red_pct = 100.0 * (1.0 - tot_n / tot_b)

    st.title("Land use and cover transitions")
    st.markdown("**Does placement matter as much as area?** Apply the exact same treated area to different parts of Montefrío and check whether you hit a 20% reduction target.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Treated area", f"{mask.sum() * base.ha:.2f} ha", f"{area_pct}%", delta_color="off")
    m2.metric("Gross loss avoided", f"{tot_b - tot_n:.0f} t/yr")
    m3.metric("Orchard reduction", f"{red_pct:.1f}%", "Goal: ≥ 20%", delta_color="off")

    left, right = st.columns([1.2, 1.0])
    with left:
        z = np.where(base.valid, mask.astype(float), np.nan)
        fm = go.Figure(go.Heatmap(z=z, colorscale=[[0, "#d4e2df"], [1, PALETTE["teal"]]], zmin=0, zmax=1, showscale=False))
        fm.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fm.update_xaxes(visible=False)
        fm.update_layout(title=f"Selected zone · {place} ({area_pct}%)")
        st.plotly_chart(clean_plotly(fm, 370), use_container_width=True)
    with right:
        fb = go.Figure(
            go.Bar(
                x=["Baseline", f"After {place}"], y=[tot_b, tot_n],
                marker_color=[PALETTE["sand"], PALETTE["teal"]],
                text=[f"{v:.0f} t/yr" for v in (tot_b, tot_n)], textposition="outside",
            )
        )
        fb.update_layout(title="Total annual gross soil loss", yaxis_title="t/yr")
        st.plotly_chart(clean_plotly(fb, 370), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 6")


if __name__ == "__main__":
    main()
