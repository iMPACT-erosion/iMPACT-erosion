"""Streamlit companion for iMPACT-Explore 3: Rainfall scenarios and storm intensity."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools import rainfall_bias as rb
from iMPACTools import rainfall_scenarios as rs


@st.cache_data(show_spinner="Loading Montefrío 10-min storms...")
def _load_storms():
    return rs.inputs(ROOT)


def main() -> None:
    st.set_page_config(page_title="Explore 3 · Storm intensity", page_icon="⛈️", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    within = st.sidebar.slider("Move rain inside each storm (%)", 0, 60, 25, 5)
    between = st.sidebar.slider("Move rain to largest monthly storm (%)", 0, 60, 15, 5)
    rain, events, depths = _load_storms()
    table, _ = rs.evaluate(events, depths, rb.redistribute, within, between)
    ref_r = float(table["EI30"].sum() / 5.0)
    new_r = float(table["EI30_new"].sum() / 5.0)

    st.title("Rainfall scenarios and storm intensity")
    st.markdown("**What if monthly rainfall totals never change — only how hard storms fall?** Shift rain within and between storms while keeping every single monthly depth fixed.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Reference mean R", f"{ref_r:.0f}")
    m2.metric("Scenario mean R", f"{new_r:.0f}", f"{(new_r / ref_r - 1):+.1%}", delta_color="off")
    m3.metric("Monthly depth change", "0.0%")

    by_year = table.groupby(table["start"].dt.year)[["EI30", "EI30_new"]].sum()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=by_year.index.astype(str), y=by_year["EI30"], name="Reference", marker_color=PALETTE["teal"]))
    fig.add_trace(go.Bar(x=by_year.index.astype(str), y=by_year["EI30_new"], name="More intense", marker_color=PALETTE["accent"]))
    fig.update_layout(barmode="group", title="Annual erosivity (identical monthly rainfall!)", xaxis_title="Year", yaxis_title="Annual R", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(clean_plotly(fig, 360), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 3")


if __name__ == "__main__":
    main()
