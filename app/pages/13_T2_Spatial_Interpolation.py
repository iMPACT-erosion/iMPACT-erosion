"""Streamlit companion for iMPACT-Test 2: Spatial interpolation."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from rasterio.transform import xy
from scipy.interpolate import griddata

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools.catchment_maps import read_aligned_maps
from iMPACTools.spatial_interpolation import idw
import pandas as pd


@st.cache_data(show_spinner="Loading DEM and K samples...")
def _load_site(site: str):
    folder = ROOT / "Case_studies" / site
    layers, grid = read_aligned_maps(folder, {"dem": "topo/dem_catchment.tif"})
    mask = np.isfinite(layers["dem"])
    frame = pd.read_excel(folder / "soil" / "K_factor.xlsx", usecols=["ID", "X", "Y", "Z"]).dropna().reset_index(drop=True)
    centres = xy(grid["transform"], *np.where(mask), offset="center")
    xi = (np.asarray(centres[0]), np.asarray(centres[1]))
    return mask, frame, xi


def _predict_grid(method: str, pts, vals, xi, power: float) -> np.ndarray:
    if method == "IDW":
        return idw(pts, vals, xi, power=power)
    out = griddata(pts, vals, xi, method=method.lower())
    if np.isnan(out).any():
        fill = griddata(pts, vals, xi, method="nearest")
        out = np.where(np.isfinite(out), out, fill)
    return out


def _loo_rmse(method: str, pts, vals, power: float) -> tuple[float, np.ndarray]:
    preds = np.empty(len(vals))
    for i in range(len(vals)):
        keep = np.arange(len(vals)) != i
        qx, qy = np.array([pts[i, 0]]), np.array([pts[i, 1]])
        if method == "IDW":
            preds[i] = idw(pts[keep], vals[keep], (qx, qy), power=power)[0]
        else:
            p = griddata(pts[keep], vals[keep], (qx, qy), method=method.lower())[0]
            if not np.isfinite(p):
                p = griddata(pts[keep], vals[keep], (qx, qy), method="nearest")[0]
            preds[i] = p
    return float(np.sqrt(np.mean((preds - vals) ** 2))), preds


def main() -> None:
    st.set_page_config(page_title="Test 2 · Spatial interpolation", page_icon="🧩", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("soil/K_factor.xlsx"))
    method = st.sidebar.radio("Method", ["IDW", "Nearest", "Linear", "Cubic"])
    power = st.sidebar.slider("IDW power", 0.5, 4.0, 2.0, 0.5, disabled=(method != "IDW"))
    mask, frame, xi = _load_site(site)
    pts = frame[["X", "Y"]].to_numpy(float)
    vals = frame["Z"].to_numpy(float)
    pred = _predict_grid(method, pts, vals, xi, power)
    grid_map = np.full(mask.shape, np.nan)
    grid_map[mask] = pred
    rmse, loo_preds = _loo_rmse(method, pts, vals, power)

    st.title("Spatial interpolation")
    st.markdown("**How do we turn scattered soil samples into a full map?** Compare four interpolation methods and test each one by holding one point out at a time.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Samples", f"{len(vals)}")
    m2.metric("Leave-one-out RMSE", f"{rmse:.5f}")
    m3.metric("Map mean K", f"{np.nanmean(pred):.4f}")

    left, right = st.columns([1.2, 1.0])
    with left:
        fig = go.Figure(
            go.Heatmap(
                z=np.round(grid_map, 4), colorscale="YlGn",
                zmin=float(vals.min()), zmax=float(vals.max()),
                colorbar=dict(title="K", len=0.82),
                hovertemplate="Row %{y}, Col %{x}<br>K = %{z:.4f}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fig.update_xaxes(visible=False)
        fig.update_layout(title=f"{site} · {method}" + (f" (p={power:g})" if method == "IDW" else ""))
        st.plotly_chart(clean_plotly(fig, 380), use_container_width=True)

    with right:
        lo, hi = float(min(vals.min(), loo_preds.min())), float(max(vals.max(), loo_preds.max()))
        sc = go.Figure()
        sc.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="grey", dash="dash"), name="1:1"))
        sc.add_trace(go.Scatter(x=vals, y=loo_preds, mode="markers", text=frame["ID"], marker=dict(size=9, color=PALETTE["teal"]), hovertemplate="<b>%{text}</b><br>Measured: %{x:.4f}<br>Held-out est.: %{y:.4f}<extra></extra>", name="Held-out"))
        sc.update_layout(title="Leave-one-out check", xaxis_title="Measured K", yaxis_title="Predicted K", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(clean_plotly(sc, 380), use_container_width=True)

    st.divider()
    render_checkpoint("Test 2")


if __name__ == "__main__":
    main()
