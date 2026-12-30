"""Streamlit companion for iMPACT-Explore 5: Changing climate and soil loss."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools.management import MONTHS


def main() -> None:
    st.set_page_config(page_title="Explore 5 · Climate & soil loss", page_icon="🌡️", layout="wide")
    apply_theme()

    base_r = np.array([10, 9, 8, 6, 4, 2, 1, 2, 7, 15, 19, 17], dtype=float)
    base_c = np.array([0.08, 0.08, 0.22, 0.25, 0.25, 0.25, 0.25, 0.25, 0.22, 0.20, 0.08, 0.08])

    st.sidebar.markdown("**Controls**")
    shift_months = st.sidebar.slider("Shift storm season (months)", -4, 4, 2)
    r_mult = st.sidebar.slider("Annual erosivity multiplier", 0.7, 1.5, 1.0, 0.05)
    shifted_r = np.roll(base_r, shift_months) * r_mult
    base_loss = base_r * base_c
    scen_loss = shifted_r * base_c
    change_pct = 100.0 * (scen_loss.sum() / base_loss.sum() - 1.0)

    st.title("Changing climate and soil loss")
    st.markdown("**What if annual erosivity stays the same, but storms move into a less protected season?** Shift the monthly storm curve against a fixed orchard cover calendar.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Annual R change", f"{(r_mult - 1):+.0%}")
    m2.metric("Storm shift", f"{shift_months:+d} month(s)")
    m3.metric("Annual soil loss change", f"{change_pct:+.1f}%")

    fig = go.Figure()
    fig.add_trace(go.Bar(x=MONTHS, y=base_loss, name="Baseline loss weight", marker_color=PALETTE["teal"]))
    fig.add_trace(go.Bar(x=MONTHS, y=scen_loss, name="Shifted climate loss weight", marker_color=PALETTE["accent"]))
    fig.update_layout(barmode="group", title="Monthly R × C exposure (fixed cover calendar)", yaxis_title="Relative loss", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(clean_plotly(fig, 360), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 5")


if __name__ == "__main__":
    main()
