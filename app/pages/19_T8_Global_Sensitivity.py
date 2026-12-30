"""Streamlit companion for iMPACT-Test 8: Global sensitivity analysis (SAFE PAWN)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools import ensemble_pawn as ep
from iMPACTools import seasonal_sensitivity as ss
from iMPACTools.catchment_maps import load_rusle_maps


@st.cache_data(show_spinner="Computing SAFE PAWN sensitivity indices...")
def _run_pawn(site: str, n: int, bins: int, shrink: int):
    maps = load_rusle_maps(ROOT / "Case_studies" / site)
    data = ep.load(ROOT, site, maps, None)
    x = data.x[:n].copy()
    y = data.y[0, :n].copy()
    if shrink != 100:
        c0 = data.meta["C"]
        new_c = c0 + (x[:, 3] - c0) * shrink / 100.0
        y *= new_c / x[:, 3]
        x[:, 3] = new_c
    # Drop constant columns (e.g. P=1 with 0 spread) before calling PAWN
    active = np.ptp(x, axis=0) > 0
    names = [name for name, keep in zip(ep.FACTORS, active) if keep]
    df = ss.scores(x[:, active], y, seed=42, repeats=10, factors=names)
    return df.index.tolist(), df["PAWN"].to_numpy(dtype=float)


def main() -> None:
    st.set_page_config(page_title="Test 8 · Global sensitivity", page_icon="⚖️", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/LS_factor.tif"))
    n = st.sidebar.slider("Sample size", 300, 2000, 1000, 100)
    bins = st.sidebar.slider("Conditioning bins", 5, 15, 10)
    shrink = st.sidebar.slider("C uncertainty width (% of default)", 10, 100, 100, 10)
    st.title("Global sensitivity analysis (PAWN)")
    st.markdown("**Which factor drives uncertainty the most — and how do we tell signal from noise?** Compare every input against a **Dummy** factor that the model ignores.")

    names, scores = _run_pawn(site, n, bins, shrink)
    dummy_val = float(scores[-1])
    top_idx = int(np.argmax(scores[:-1]))
    m1, m2, m3 = st.columns(3)
    m1.metric("Most influential", names[top_idx], f"PAWN = {scores[top_idx]:.2f}", delta_color="off")
    m2.metric("Dummy (noise floor)", f"{dummy_val:.2f}")
    m3.metric("Draws used", f"{n:,}")

    colors = [PALETTE["sand"] if name == "Dummy" else (PALETTE["accent"] if i == top_idx else PALETTE["teal"]) for i, name in enumerate(names)]
    fig = go.Figure(
        go.Bar(
            y=names, x=scores, orientation="h", marker_color=colors,
            text=[f"{v:.2f}" for v in scores], textposition="outside",
        )
    )
    fig.add_vline(x=dummy_val, line_dash="dash", line_color=PALETTE["sand"])
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(0.35, float(scores.max()) * 1.25)], title="PAWN KS index (median)")
    fig.update_layout(title=f"{site} · SAFE PAWN sensitivity ranking (M1)")
    st.plotly_chart(clean_plotly(fig, 360), use_container_width=True)

    st.divider()
    render_checkpoint("Test 8")


if __name__ == "__main__":
    main()
