"""Streamlit companion for iMPACT-Start 9: Land cover and support practices (C & P)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools.management import MONTHS, PRACTICES, PRESETS, example_events


@st.cache_data(show_spinner="Reading Montefrío storm calendar...")
def _load_weights() -> np.ndarray:
    events = example_events(ROOT)
    monthly = events.groupby(events["start"].dt.month)["EI30"].sum().reindex(range(1, 13), fill_value=0)
    return (monthly / monthly.sum()).to_numpy()


def main() -> None:
    st.set_page_config(page_title="Start 9 · Cover & practices", page_icon="🌿", layout="wide")
    apply_theme()

    weights = _load_weights()
    st.sidebar.markdown("**Controls**")
    preset = st.sidebar.selectbox("Cover starting point", list(PRESETS))
    base, canopy, default_ground = PRESETS[preset]
    ground = st.sidebar.slider("Ground cover during treatment (%)", 0, 100, int(default_ground), 5)
    start = st.sidebar.slider("First month of extra cover", 1, 12, 11, format="Month %d")
    duration = st.sidebar.slider("Duration (months)", 0, 12, 4)
    practice = st.sidebar.selectbox("Support practice (P)", [k for k in PRACTICES if k != "Custom P"])
    p_val = 0.6 if practice == "Contouring" else PRACTICES[practice]

    protected = (np.arange(1, 13) - start) % 12 < duration
    treated = base * (1 - 0.5 * canopy / 100.0) * (1 - 0.9 * ground / 100.0)
    ratios = np.where(protected, treated, base)
    c_val = float(np.dot(weights, ratios))
    share_covered = float(weights[protected].sum())

    st.title("Land cover and support practices (C & P)")
    st.markdown("**You can protect the soil for four consecutive months. When would you start?** Match your ground cover to the stormiest months to cut annual erosion most.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Erosivity covered", f"{share_covered:.0%}")
    m2.metric("Annual C × P", f"{c_val * p_val:.3f}", f"C = {c_val:.3f}, P = {p_val:.2f}", delta_color="off")
    m3.metric("Estimated reduction", f"{(1 - (c_val * p_val) / base):.0%}")

    left, right = st.columns([1.4, 1.0])
    with left:
        colors = [PALETTE["teal"] if flag else PALETTE["sand"] for flag in protected]
        fig_m = go.Figure(
            go.Bar(
                x=MONTHS, y=weights * 100, marker_color=colors,
                text=[f"{v:.0f}%" for v in weights * 100], textposition="outside",
                hovertemplate="%{x}: %{y:.1f}% of annual erosivity<extra></extra>",
            )
        )
        fig_m.update_layout(title="Green = protected months (Montefrío storm calendar)", yaxis_title="Share of erosivity (%)")
        st.plotly_chart(clean_plotly(fig_m, 340), use_container_width=True)

    with right:
        labels = ["Initial", "Cover only", "Practice only", "Both"]
        remaining = [100.0, 100.0 * c_val / base, 100.0 * p_val, 100.0 * c_val * p_val / base]
        fig_b = go.Figure(
            go.Bar(
                y=labels, x=remaining, orientation="h",
                marker_color=[PALETTE["sand"], PALETTE["teal"], PALETTE["outlet"], PALETTE["accent"]],
                text=[f"{v:.0f}%" for v in remaining], textposition="outside",
            )
        )
        fig_b.update_yaxes(autorange="reversed")
        fig_b.update_xaxes(range=[0, 125], title="% of initial soil loss remaining")
        fig_b.update_layout(title="Combined effect (effects multiply)")
        st.plotly_chart(clean_plotly(fig_b, 340), use_container_width=True)

    st.divider()
    render_checkpoint("Start 9")


if __name__ == "__main__":
    main()
