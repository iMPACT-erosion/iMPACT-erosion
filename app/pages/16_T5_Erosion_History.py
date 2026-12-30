"""Streamlit companion for iMPACT-Test 5: Reconstructing soil erosion history."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools.erosion_history import rainfall


@st.cache_data(show_spinner="Auditing historical rainfall...")
def _load_rain(site: str):
    _, audit, totals = rainfall(ROOT / "Case_studies" / site)
    return totals.loc[audit["complete"]]


def main() -> None:
    st.set_page_config(page_title="Test 5 · Erosion history", page_icon="📅", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", ["Montefrio", "SantaCruz"])
    monthly = _load_rain(site)
    years = monthly.index.tolist()
    if len(years) < 2:
        st.warning("At least two complete years are needed to compare scenarios.")
        return
    start_year = st.sidebar.select_slider("Conservation start year", years,
                                          value=2012 if 2012 in years else years[len(years) // 2])
    c_before = st.sidebar.slider("C before conservation", 0.05, 0.80, 0.35, 0.05)
    c_after = st.sidebar.slider("C after conservation", 0.02, 0.50, 0.15, 0.05)
    annual_rain = monthly.sum(axis=1)
    p_mfi = monthly.pow(2).sum(axis=1) / annual_rain.clip(lower=1e-9)
    ref_mfi = float(p_mfi.mean())
    proxy_r = 700.0 * p_mfi / max(ref_mfi, 1e-9)
    c_series = np.where(annual_rain.index >= start_year, c_after, c_before)
    baseline_loss = proxy_r * 0.03 * 2.0 * c_before
    scenario_loss = proxy_r * 0.03 * 2.0 * c_series

    st.title("Reconstructing soil erosion history")
    st.caption("Only full calendar years with rainfall totals for all 12 months are included.")
    st.markdown("**How much soil would an earlier conservation shift have saved?** Scale reference erosivity using the Modified Fournier Index (MFI) and compare cumulative losses.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Years covered", f"{len(annual_rain)}")
    m2.metric("Baseline cumulative", f"{baseline_loss.sum():,.0f} t/ha")
    m3.metric("Saved with shift", f"{(baseline_loss - scenario_loss).sum():,.0f} t/ha")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=annual_rain.index, y=baseline_loss.cumsum(), mode="lines+markers", name="No conservation", line=dict(color=PALETTE["accent"], width=2.8)))
    fig.add_trace(go.Scatter(x=annual_rain.index, y=scenario_loss.cumsum(), mode="lines+markers", name=f"Shift in {start_year}", line=dict(color=PALETTE["teal"], width=2.8)))
    fig.update_layout(title=f"{site} · cumulative illustrative soil loss (t/ha)", xaxis_title="Year", yaxis_title="Cumulative t/ha", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(clean_plotly(fig, 380), use_container_width=True)

    st.divider()
    render_checkpoint("Test 5")


if __name__ == "__main__":
    main()
