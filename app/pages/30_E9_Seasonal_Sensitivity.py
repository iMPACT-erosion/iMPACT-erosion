"""Streamlit companion for iMPACT-Explore 9: Sensitivity across seasons and scenarios."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools import robust_decisions as rd
from iMPACTools import seasonal_sensitivity as ss


@st.cache_data(show_spinner="Running seasonal SAFE PAWN analysis...")
def _compute(plan: str, draws: int, bins: int):
    data = ss.load(ROOT, None)
    inputs, losses = rd.rebuild(data)
    X = inputs.to_numpy()[:draws]
    y = losses[plan].to_numpy()[:draws]
    df = ss.scores(X, y, seed=42, repeats=10, factors=ss.FACTORS)
    return df.index.tolist(), df["PAWN"].to_numpy(dtype=float)


def main() -> None:
    st.set_page_config(page_title="Explore 9 · Seasonal sensitivity", page_icon="🍂", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    plan = st.sidebar.radio("Mitigation plan", ss.PLANS)
    draws = st.sidebar.slider("Paired draws", 300, 1000, 800, 100)
    bins = st.sidebar.slider("PAWN bins", 5, 12, 8)
    names, scores = _compute(plan, draws, bins)
    dummy = float(scores[-1])
    top = int(np.argmax(scores[:-1]))

    st.title("Sensitivity across seasons and scenarios")
    st.markdown("**Does the most influential factor change when you switch mitigation plans?** Compare seasonal erosivity, soil erodibility and treatment effectiveness against a **Dummy** control.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Top factor", names[top], f"PAWN = {scores[top]:.2f}", delta_color="off")
    m2.metric("Dummy noise floor", f"{dummy:.2f}")
    m3.metric("Plan", plan)

    colors = [PALETTE["sand"] if nm == "Dummy" else (PALETTE["accent"] if i == top else PALETTE["teal"]) for i, nm in enumerate(names)]
    fig = go.Figure(go.Bar(y=names, x=scores, orientation="h", marker_color=colors, text=[f"{v:.2f}" for v in scores], textposition="outside"))
    fig.add_vline(x=dummy, line_dash="dash", line_color=PALETTE["sand"])
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(0.35, float(scores.max()) * 1.25)], title="PAWN KS index (median)")
    fig.update_layout(title=f"Montefrío · annual loss sensitivity ({plan})")
    st.plotly_chart(clean_plotly(fig, 360), use_container_width=True)

    st.divider()
    render_checkpoint("Explore 9")


if __name__ == "__main__":
    main()
