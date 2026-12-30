"""Streamlit companion for iMPACT-Test 9: Model calibration and equifinality."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools import calibration
from iMPACTools import equifinality as eq
from iMPACTools import joint_monte_carlo as jmc
from iMPACTools.catchment_maps import load_rusle_maps
from iMPACTools import performance as perf


@st.cache_data(show_spinner="Loading western calibration split...")
def _load_calib(site: str):
    folder = ROOT / "Case_studies" / site
    maps = load_rusle_maps(folder)
    ensemble = jmc.load(ROOT, site, maps, None)
    points = calibration.sample_points(folder, maps, calibration.SYNTHETIC)
    points["target"] = calibration.practice_loss(700.0 * points["K"] * points["LS"], seed=42)
    data = eq.prepare(ensemble, points, calibration.SYNTHETIC)
    x = data.selected[:, data.west]
    y = data.points.loc[data.points["fit"], "target"].to_numpy()
    best_c = np.clip((x * y).sum(axis=1) / (x * x).sum(axis=1), 0.0, 1.0)
    table = eq.summary(data, dict(zip(jmc.MODELS, best_c)), 0.20)
    return data, table, x, y


def main() -> None:
    st.set_page_config(page_title="Test 9 · Calibration", page_icon="🎛️", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/LS_factor.tif"))
    trial_c = st.sidebar.slider("Manual C (try fitting M1)", 0.01, 0.80, 0.20, 0.01)
    tol = st.sidebar.slider("Equifinality allowance (% above best RMSE)", 0, 50, 5, 1)
    data, table, x, y = _load_calib(site)
    limit, keep = eq.accepted(table, tol)
    manual_rmse = float(np.sqrt(np.mean((x[0] * trial_c - y) ** 2)))
    best_rmse = float(table["RMSE_fit"].min())

    st.title("Model calibration and equifinality")
    st.markdown("**Can different equations achieve almost the same fit with very different parameters?** Slide `C` manually, then check how many of the eight formulations fall inside your RMSE allowance.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Manual RMSE (M1)", f"{manual_rmse:.2f}")
    m2.metric("Best fitted RMSE", f"{best_rmse:.2f}")
    m3.metric("Equifinal models", f"{int(keep.sum())} of 8")

    left, right = st.columns(2)
    with left:
        colors = [PALETTE["teal"] if ok else "#7f929b" for ok in keep]
        fig = go.Figure(
            go.Bar(
                x=table.index, y=table["RMSE_fit"], marker_color=colors,
                text=[f"C={c:.2f}" for c in table["C_fit"]], textposition="outside",
                hovertemplate="<b>%{x}</b><br>RMSE: %{y:.2f}<br>Fitted C: %{text}<extra></extra>",
            )
        )
        fig.add_hline(y=limit, line_dash="dash", line_color=PALETTE["accent"])
        fig.update_layout(title=f"Fitted RMSE across 8 models (allowance ≤ {limit:.2f})", yaxis_title="Western RMSE")
        st.plotly_chart(clean_plotly(fig, 350), use_container_width=True)
    with right:
        pred = x[0] * trial_c
        hi = float(max(y.max(), pred.max())) * 1.08
        sc = go.Figure()
        sc.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(color="grey", dash="dash"), name="1:1"))
        sc.add_trace(go.Scatter(x=y, y=pred, mode="markers", marker=dict(size=10, color=PALETTE["accent"]), name=f"M1 (C={trial_c:.2f})"))
        sc.update_layout(title="Manual fit on western points", xaxis_title="Target (t/ha/yr)", yaxis_title="Predicted (t/ha/yr)", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(clean_plotly(sc, 350), use_container_width=True)

    st.divider()
    render_checkpoint("Test 9")


if __name__ == "__main__":
    main()
