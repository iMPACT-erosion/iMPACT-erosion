"""Streamlit companion for iMPACT-Explore 2: A baseline for scenario comparisons."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools.catchment_maps import load_rusle_maps


@st.cache_data(show_spinner="Loading reference baseline...")
def _load(site: str):
    return load_rusle_maps(ROOT / "Case_studies" / site)


def main() -> None:
    st.set_page_config(page_title="Explore 2 · Scenario baseline", page_icon="📏", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/LS_factor.tif"))
    drop_pct = st.sidebar.slider("Missing edge coverage in scenario (%)", 0, 40, 15, 5)
    c_change = st.sidebar.slider("True C change on shared land (%)", -50, 50, -10, 5)
    maps = _load(site)
    base = 700.0 * maps.K * maps.LS * 0.20
    # Drop the highest-row cells to illustrate footprint mismatch vs real erosion change
    rows_valid = np.where(maps.valid)[0]
    cut = np.quantile(rows_valid, 1.0 - drop_pct / 100.0) if drop_pct > 0 else rows_valid.max() + 1
    row_grid = np.indices(maps.valid.shape)[0]
    shared = maps.valid & (row_grid <= cut)
    scen = np.where(shared, base * (1.0 + c_change / 100.0), np.nan)

    tot_base = float(np.nansum(base) * maps.cell_ha)
    tot_shared_base = float(np.nansum(base[shared]) * maps.cell_ha)
    tot_scen = float(np.nansum(scen) * maps.cell_ha)
    naive_pct = 100.0 * (tot_scen / tot_base - 1.0)
    paired_pct = 100.0 * (tot_scen / tot_shared_base - 1.0)

    st.title("A baseline for scenario comparisons")
    st.markdown("**What happens if a scenario map covers less land than the baseline?** Comparing totals across different footprints confuses missing pixels with real erosion change.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Shared area", f"{shared.sum() * maps.cell_ha:.2f} ha", f"of {maps.area:.2f} ha", delta_color="off")
    m2.metric("Naive total change", f"{naive_pct:+.1f}%", "wrong footprint!", delta_color="off")
    m3.metric("Paired change (same cells)", f"{paired_pct:+.1f}%", "correct!", delta_color="off")

    fig = go.Figure(
        go.Bar(
            x=["Full baseline", "Shared baseline", "Scenario (shared)"],
            y=[tot_base, tot_shared_base, tot_scen],
            marker_color=[PALETTE["sand"], PALETTE["teal"], PALETTE["accent"]],
            text=[f"{v:.0f} t/yr" for v in (tot_base, tot_shared_base, tot_scen)],
            textposition="outside",
        )
    )
    fig.update_layout(title=f"{site} · total annual gross loss (t/yr)", yaxis_title="t/yr")
    st.plotly_chart(clean_plotly(fig, 350), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 2")


if __name__ == "__main__":
    main()
