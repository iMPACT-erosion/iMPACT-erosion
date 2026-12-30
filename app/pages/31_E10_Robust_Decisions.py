"""Streamlit companion for iMPACT-Explore 10: Robust decisions under uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools import robust_decisions as rd


@st.cache_data(show_spinner="Loading 1,000 paired future draws...")
def _load():
    return rd.load(ROOT, None)


def main() -> None:
    st.set_page_config(page_title="Explore 10 · Robust decisions", page_icon="🧭", layout="wide")
    apply_theme()

    data = _load()
    st.sidebar.markdown("**Controls**")
    budget = st.sidebar.slider("Budget ceiling (€)", 0, 3000, int(data.budget), 100)
    target = st.sidebar.slider("Soil-saving target (%)", 0, 60, 20, 5)
    rule = st.sidebar.radio("Decision rule", rd.RULES)
    losses = data.losses
    best_each = losses.min(axis=1)
    saved_pct = 100.0 * (1.0 - losses.div(losses["Untreated"], axis=0))
    costs = data.plans["ha"] * pd.Series({"Untreated": 0.0, "Cover": data.cover, "Strips": data.strip, "Both": data.cover + data.strip})
    affordable = costs <= budget

    report = pd.DataFrame(
        {
            "Mean loss": losses.mean(),
            "Worst loss": losses.max(),
            "Max regret": losses.sub(best_each, axis=0).max(),
            "Target met (%)": 100.0 * (saved_pct >= target).mean(),
            "Cost (€)": costs,
        }
    )
    feasible = report.loc[affordable]
    win = rd.leaders(feasible, rule) if not feasible.empty else []

    st.title("Robust decisions under uncertainty")
    st.markdown("**Which affordable plan would you defend before seeing the future?** Compare mean loss, worst outcomes, maximum regret and target attainment across 1,000 paired futures.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Recommended plan", ", ".join(win) if win else "None")
    m2.metric("Affordable plans", f"{int(affordable.sum())} of 4")
    m3.metric("Target", f"≥ {target}% saved")

    fig = make_subplots(rows=1, cols=3, subplot_titles=("Mean loss (t/yr ↓)", f"≥ {target}% saved (% ↑)", "Max regret (t/yr ↓)"), shared_yaxes=True)
    colors = [PALETTE["teal"] if n in win else "#6f858f" for n in report.index]
    for col, key in enumerate(["Mean loss", "Target met (%)", "Max regret"], start=1):
        fig.add_trace(
            go.Bar(
                y=report.index, x=report[key], orientation="h", marker_color=colors,
                text=[f"{v:.1f}" for v in report[key]], textposition="outside", showlegend=False,
            ),
            row=1, col=col,
        )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="Montefrío · 1,000 paired future scenarios (teal = winner under current rule)")
    st.plotly_chart(clean_plotly(fig, 340), use_container_width=True)

    with st.expander("View full decision table"):
        st.dataframe(report.round(1), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 10")


if __name__ == "__main__":
    main()
