"""Streamlit companion for iMPACT-Start 6: Rainfall erosivity (R)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ui import PALETTE, ROOT, apply_theme, clean_plotly, render_checkpoint
from iMPACTools.erosivity import SOURCES, catalogue, read_record, storm


@st.cache_data(show_spinner="Reading sub-daily rainfall record...")
def _load_events(label: str):
    site, fname, step = SOURCES[label]
    path = ROOT / "Case_studies" / site / "climate" / fname
    rain = read_record(path, step)
    events = catalogue(rain, step)
    usable = events.loc[events["bounded"] & events["eligible"]].copy()
    return rain, step, usable


def build_compare_storms(share: int) -> tuple[go.Figure, float, float]:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Uniform storm (25% in peak 30 min)", f"Concentrated ({share}% in peak 30 min)"), shared_yaxes=True)
    x = np.arange(12) * 10
    ei_vals = []
    for col, frac in [(1, 0.25), (2, share / 100.0)]:
        p = np.full(12, 24 * (1 - frac) / 9)
        p[3:6] = 24 * frac / 3
        info = storm(p, 10)
        ei_vals.append(float(info["EI30"]))
        fig.add_vrect(x0=30, x1=60, fillcolor="rgba(217,155,82,0.28)", line_width=0, row=1, col=col)
        fig.add_trace(
            go.Bar(
                x=x + 5, y=p * 6, width=9, marker_color=PALETTE["teal"] if col == 1 else PALETTE["accent"],
                hovertemplate="Minute %{x}<br>Intensity: %{y:.1f} mm/h<extra></extra>",
                showlegend=False,
            ),
            row=1, col=col,
        )
        fig.add_annotation(
            x=60, y=47, text=f"I₃₀ = {info['I30']:.0f} mm/h · EI₃₀ = {info['EI30']:.0f}",
            showarrow=False, row=1, col=col,
        )
    fig.update_yaxes(title_text="Intensity (mm/h)", range=[0, 52], row=1, col=1)
    fig.update_xaxes(title_text="Minutes")
    return clean_plotly(fig, 320), ei_vals[0], ei_vals[1]


def main() -> None:
    st.set_page_config(page_title="Start 6 · Rainfall erosivity", page_icon="🌧️", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    share = st.sidebar.slider("Share of 24 mm in peak 30 min (%)", 25, 100, 75, 5)
    avail = {lbl: meta for lbl, meta in SOURCES.items() if (ROOT / "Case_studies" / meta[0] / "climate" / meta[1]).is_file()}
    record_label = st.sidebar.selectbox("Rainfall record", list(avail))
    st.title("Rainfall erosivity (R)")
    st.markdown("**Two orchards receive 24 mm today. Do they face the same erosion risk?** Drag the slider to pack more rain into one short burst and watch $EI_{30}$ jump.")

    fig, ei_base, ei_trial = build_compare_storms(share)
    m1, m2, m3 = st.columns(3)
    m1.metric("Uniform EI₃₀", f"{ei_base:.0f}")
    m2.metric("Burst EI₃₀", f"{ei_trial:.0f}", f"{ei_trial / ei_base:.1f}×", delta_color="off")

    rain, step, usable = _load_events(record_label)
    annual = usable.groupby(usable["start"].dt.year)["EI30"].sum() if not usable.empty else None
    mean_r = float(annual.mean()) if annual is not None and len(annual) else 0.0
    m3.metric("Mean annual R", f"{mean_r:.0f}", f"{len(usable)} storms", delta_color="off")

    st.plotly_chart(fig, use_container_width=True)

    if annual is not None and len(annual):
        af = go.Figure(
            go.Bar(
                x=annual.index.astype(str), y=annual.values,
                marker_color=PALETTE["deep_teal"],
                text=[f"{v:.0f}" for v in annual.values], textposition="outside",
                hovertemplate="Year %{x}<br>Annual R: %{y:.0f}<extra></extra>",
            )
        )
        af.update_layout(title=f"Annual erosivity · {record_label}", xaxis_title="Year", yaxis_title="MJ mm ha⁻¹ h⁻¹ yr⁻¹")
        st.plotly_chart(clean_plotly(af, 290), use_container_width=True)

    st.divider()
    render_checkpoint("Start 6")


if __name__ == "__main__":
    main()
