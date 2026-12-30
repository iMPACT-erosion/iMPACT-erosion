"""Streamlit companion for iMPACT-Explore 8: Comparing mitigation strategies."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools import mitigation as mit


@st.cache_data(show_spinner="Loading mitigation baseline...")
def _load():
    return mit.load(ROOT, None)


def main() -> None:
    st.set_page_config(page_title="Explore 8 · Mitigation budget", page_icon="💶", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    budget = st.sidebar.slider("Annual budget (€)", 0, 4000, 1200, 100)
    cover_cost = st.sidebar.slider("Cover cost (€/ha/yr)", 50, 500, 200, 25)
    strip_cost = st.sidebar.slider("Contour strips cost (€/ha/yr)", 100, 800, 400, 50)
    base, m = _load()
    total_area = float(base.valid.sum() * base.ha)
    total_gross = float(np.nansum(base.A) * base.ha)
    valid_cells = np.flatnonzero(base.valid)
    ranked = valid_cells[np.argsort(-base.A.flat[valid_cells], kind="stable")]
    a_sorted = base.A.flat[ranked] * base.ha

    cover_eff = 1.0 - float((m["R_trial"] @ m["C_trial"]) / (m["R_trial"] @ m["C"]))
    strip_eff = 1.0 - 0.35
    both_eff = 1.0 - (1.0 - cover_eff) * (1.0 - strip_eff)

    rows = []
    for name, cost, eff in [("Cover", cover_cost, cover_eff), ("Strips", strip_cost, strip_eff), ("Both", cover_cost + strip_cost, both_eff)]:
        max_ha = min(total_area, budget / max(cost, 1e-6))
        n = min(len(ranked), int(np.floor(max_ha / base.ha)))
        avoided = float(a_sorted[:n].sum() * eff)
        rows.append(dict(plan=name, treated_ha=n * base.ha, avoided=avoided, remaining=total_gross - avoided, eff_pct=100 * eff))

    st.title("Comparing mitigation strategies")
    st.markdown("**How much soil can you protect with a fixed annual budget?** Compare seasonal cover, contour strips and combined measures placed on the highest-loss land first.")

    best = max(rows, key=lambda r: r["avoided"])
    m1, m2, m3 = st.columns(3)
    m1.metric("Best plan", best["plan"])
    m2.metric("Soil avoided", f"{best['avoided']:.0f} t/yr", f"{100 * best['avoided'] / total_gross:.1f}%", delta_color="off")
    m3.metric("Treated area", f"{best['treated_ha']:.2f} ha")

    fig = go.Figure(
        go.Bar(
            x=[r["plan"] for r in rows],
            y=[r["avoided"] for r in rows],
            marker_color=[PALETTE["teal"], PALETTE["accent"], PALETTE["outlet"]],
            text=[f"{r['avoided']:.0f} t/yr ({r['treated_ha']:.1f} ha)" for r in rows],
            textposition="outside",
        )
    )
    fig.update_layout(title=f"Avoided soil loss for €{budget:,}/yr", yaxis_title="Avoided loss (t/yr)")
    st.plotly_chart(clean_plotly(fig, 360), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 8")


if __name__ == "__main__":
    main()
