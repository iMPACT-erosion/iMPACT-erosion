"""Streamlit companion for iMPACT-Test 10: Spatial validation & predictive uncertainty."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools import calibration
from iMPACTools import ensemble_validation as ev
from iMPACTools.catchment_maps import load_rusle_maps
from iMPACTools import performance as perf


@st.cache_data(show_spinner="Running blind eastern validation...")
def _load_val(site: str, allowance: int, level: int):
    folder = ROOT / "Case_studies" / site
    maps = load_rusle_maps(folder)
    points = calibration.sample_points(folder, maps, calibration.SYNTHETIC)
    points["target"] = calibration.practice_loss(700.0 * points["K"] * points["LS"], seed=42)
    data = ev.load(ROOT, site, maps, points, calibration.SYNTHETIC, None)
    run = ev.freeze(data, allowance=allowance, seed=42, repeats=1500)
    scores = ev.evaluate(run, level)
    return run, scores


def main() -> None:
    st.set_page_config(page_title="Test 10 · Validation", page_icon="✅", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/LS_factor.tif"))
    allowance = st.sidebar.slider("Western RMSE allowance (%)", 0, 30, 5, 5)
    level = st.sidebar.slider("Predictive interval (%)", 50, 95, 90, 5)
    group = st.sidebar.radio("Model group", ev.GROUPS)
    run, scores = _load_val(site, allowance, level)
    iv = ev.intervals(run, group, level)
    east = run.data.sample.loc[~run.data.west].reset_index(drop=True)
    y = east["target"].to_numpy()
    cov = float(np.mean((y >= iv["low"]) & (y <= iv["high"])) * 100.0)
    rmse = float(np.sqrt(np.mean((iv["prediction"] - y) ** 2)))

    st.title("Validation and predictive uncertainty")
    st.markdown("**Do your western fits still hold up in the unseen east?** Freeze the rule on the west first, then inspect prediction intervals on eastern observations.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Blind eastern RMSE", f"{rmse:.2f}")
    m2.metric(f"{level}% interval coverage", f"{cov:.0f}%")
    m3.metric("Mean interval width", f"{iv['width'].mean():.1f} t/ha/yr")

    order = np.argsort(y)
    xs = np.arange(len(y))
    fig = go.Figure()
    for i, idx in enumerate(order):
        fig.add_trace(
            go.Scatter(
                x=[i, i], y=[iv["low"].iloc[idx], iv["high"].iloc[idx]], mode="lines",
                line=dict(color="rgba(13,115,103,0.55)", width=6), showlegend=False, hoverinfo="skip",
            )
        )
    fig.add_trace(go.Scatter(x=xs, y=iv["prediction"].to_numpy()[order], mode="markers", name=f"{group} prediction", marker=dict(size=8, color=PALETTE["teal"])))
    fig.add_trace(go.Scatter(x=xs, y=y[order], mode="markers", name="Observed (east)", marker=dict(size=9, color=PALETTE["accent"], symbol="diamond")))
    fig.update_layout(title=f"{site} · unseen eastern points ({group})", xaxis_title="Points (sorted by observed value)", yaxis_title="t/ha/yr", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(clean_plotly(fig, 390), use_container_width=True)

    st.divider()
    render_checkpoint("Test 10")


if __name__ == "__main__":
    main()
