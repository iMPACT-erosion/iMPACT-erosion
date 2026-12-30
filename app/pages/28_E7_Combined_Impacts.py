"""Streamlit companion for iMPACT-Explore 7: Combined climate and land use impacts."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools import combined_impacts as ci


@st.cache_data(show_spinner="Loading combined Montefrío scenarios...")
def _load():
    return ci.load(ROOT, None)


def main() -> None:
    st.set_page_config(page_title="Explore 7 · Combined impacts", page_icon="🔀", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    r_scale = st.sidebar.slider("Climate erosivity multiplier", 0.7, 1.8, 1.25, 0.05)
    c_cut = st.sidebar.slider("Cover protection on priority 20% (%)", 0, 80, 50, 5)
    base, mask, m, _ = _load()
    base_tot = float(np.nansum(base.A) * base.ha)
    clim_map = base.A * r_scale
    land_map = np.where(mask, base.A * (1.0 - c_cut / 100.0), base.A)
    comb_map = np.where(mask, clim_map * (1.0 - c_cut / 100.0), clim_map)

    totals = [
        base_tot,
        float(np.nansum(clim_map) * base.ha),
        float(np.nansum(land_map) * base.ha),
        float(np.nansum(comb_map) * base.ha),
    ]
    additive = totals[1] + totals[2] - totals[0]
    interaction = totals[3] - additive

    st.title("Combined climate and land use impacts")
    st.markdown("**Do climate change and conservation simply add up?** Cross two climates with two land-use plans and measure the **interaction** term.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Climate only", f"{totals[1]:.0f} t/yr", f"{(totals[1]/totals[0]-1):+.1%}", delta_color="off")
    m2.metric("Combined", f"{totals[3]:.0f} t/yr", f"{(totals[3]/totals[0]-1):+.1%}", delta_color="off")
    m3.metric("Interaction", f"{interaction:+.1f} t/yr", "Combined − additive", delta_color="off")

    fig = go.Figure(
        go.Bar(
            x=["Baseline", "Climate only", "Land only", "Additive sum", "Combined (actual)"],
            y=[totals[0], totals[1], totals[2], additive, totals[3]],
            marker_color=[PALETTE["ink"], PALETTE["accent"], PALETTE["teal"], PALETTE["sand"], PALETTE["outlet"]],
            text=[f"{v:.0f}" for v in (totals[0], totals[1], totals[2], additive, totals[3])],
            textposition="outside",
        )
    )
    fig.update_layout(title="Montefrío · gross annual loss across scenarios (t/yr)", yaxis_title="t/yr")
    st.plotly_chart(clean_plotly(fig, 380), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 7")


if __name__ == "__main__":
    main()
