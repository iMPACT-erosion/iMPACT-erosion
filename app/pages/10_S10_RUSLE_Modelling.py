"""Streamlit companion for iMPACT-Start 10: Soil erosion modelling with RUSLE."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools.catchment_maps import load_rusle_maps


@st.cache_data(show_spinner="Loading RUSLE factor maps...")
def _load_maps(site: str):
    return load_rusle_maps(ROOT / "Case_studies" / site)


def _strategy_curve(A: np.ndarray, K: np.ndarray, LS: np.ndarray, valid: np.ndarray, area_pct: int, c_cut: int):
    cells = np.flatnonzero(valid)
    a_v = A.flat[cells]
    total = float(a_v.sum())
    orders = {
        "Random": np.random.default_rng(42).permutation(len(cells)),
        "Highest K": np.argsort(-K.flat[cells], kind="stable"),
        "Highest LS": np.argsort(-LS.flat[cells], kind="stable"),
        "Highest loss first": np.argsort(-a_v, kind="stable"),
    }
    n_treat = max(1, round(len(cells) * area_pct / 100.0)) if area_pct > 0 else 0
    results = {}
    chosen_mask = np.zeros(A.shape, dtype=bool)
    for name, idx in orders.items():
        if n_treat == 0:
            results[name] = 0.0
        else:
            pick = idx[:n_treat]
            results[name] = 100.0 * (a_v[pick].sum() * (c_cut / 100.0)) / total
            if name == "Highest loss first":
                chosen_mask.flat[cells[pick]] = True
    return results, chosen_mask


def main() -> None:
    st.set_page_config(page_title="Start 10 · RUSLE", page_icon="🧮", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/LS_factor.tif"))
    R = st.sidebar.slider("R · Rainfall erosivity", 200, 1500, 700, 25)
    C = st.sidebar.slider("C · Cover factor", 0.02, 1.00, 0.20, 0.02)
    P = st.sidebar.slider("P · Support practice", 0.10, 1.00, 1.00, 0.05)
    area_pct = st.sidebar.slider("Area to treat (%)", 5, 100, 20, 5)
    c_cut = st.sidebar.slider("Cover reduction on treated land (%)", 10, 100, 50, 5)
    maps = _load_maps(site)
    A = R * maps.K * maps.LS * C * P
    total_t = float(np.nansum(A) * maps.cell_ha)
    results, best_mask = _strategy_curve(A, maps.K, maps.LS, maps.valid, area_pct, c_cut)

    st.title("Soil erosion modelling with RUSLE")
    st.markdown("**You can improve cover on one fifth of an orchard. Where would you start?** Compare four targeting rules across the catchment.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Gross loss", f"{total_t:,.0f} t/yr", f"{np.nanmean(A):.1f} t/ha/yr", delta_color="off")
    m2.metric("Area treated", f"{maps.area * area_pct / 100:.2f} ha", f"{area_pct}% of orchard", delta_color="off")
    m3.metric("Best reduction", f"{results['Highest loss first']:.1f}%", "Highest loss first", delta_color="off")

    left, right = st.columns([1.2, 1.0])
    with left:
        view = st.radio("Map view", ["Gross loss (A)", f"Top {area_pct}% priority zone", "K · Soil", "LS · Terrain"], horizontal=True, label_visibility="collapsed")
        if view == "Gross loss (A)":
            arr, cs, lo, hi, title = A, "YlOrRd", 0, float(np.nanpercentile(A, 98)), "Gross loss (t/ha/yr)"
        elif view == "K · Soil":
            arr, cs, lo, hi, title = maps.K, "YlGn", float(np.nanmin(maps.K)), float(np.nanmax(maps.K)), "Soil erodibility (K)"
        elif view == "LS · Terrain":
            arr, cs, lo, hi, title = maps.LS, "YlOrBr", 0, float(np.nanpercentile(maps.LS, 98)), "Topographic factor (LS)"
        else:
            arr = np.where(maps.valid, best_mask.astype(float), np.nan)
            cs, lo, hi, title = [[0, "#d4e2df"], [1, PALETTE["accent"]]], 0, 1, f"Priority cells ({area_pct}% highest loss)"
        fig_m = go.Figure(go.Heatmap(z=np.round(arr, 3), colorscale=cs, zmin=lo, zmax=hi, colorbar=dict(len=0.82)))
        fig_m.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fig_m.update_xaxes(visible=False)
        fig_m.update_layout(title=f"{site} · {title}")
        st.plotly_chart(clean_plotly(fig_m, 390), use_container_width=True)

    with right:
        names = list(results)
        vals = [results[k] for k in names]
        fig_b = go.Figure(
            go.Bar(
                y=names, x=vals, orientation="h",
                marker_color=[PALETTE["sand"], "#5c9ead", PALETTE["outlet"], PALETTE["teal"]],
                text=[f"{v:.1f}%" for v in vals], textposition="outside",
            )
        )
        fig_b.update_yaxes(autorange="reversed")
        fig_b.update_xaxes(range=[0, max(25.0, max(vals) * 1.25)], title="Orchard gross loss avoided (%)")
        fig_b.update_layout(title=f"Avoided loss by targeting strategy ({area_pct}% area)")
        st.plotly_chart(clean_plotly(fig_b, 390), use_container_width=True)

    st.markdown(
        "<div class='impact-callout'>RUSLE estimates <strong>gross hillslope detachment</strong> only. "
        "Open <strong>Lesson 11</strong> in the sidebar to see how much of this soil actually reaches the outlet.</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    render_checkpoint("Start 10")


if __name__ == "__main__":
    main()
