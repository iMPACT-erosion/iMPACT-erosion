"""Streamlit companion for iMPACT-Start 7: Soil erodibility (K)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools.erodibility import PERMEABILITY, STRUCTURE, UNIT, read_samples


def k_terms(silt: float, clay: float, vfs: float, om: float, structure: int, permeability: int):
    M = (silt + vfs) * (100.0 - clay)
    scale = 0.1317 / 100.0
    texture_om = scale * 2.1e-4 * (12.0 - om) * M**1.14
    struct_t = scale * 3.25 * (structure - 2)
    perm_t = scale * 2.5 * (permeability - 3)
    return texture_om, struct_t, perm_t


@st.cache_data(show_spinner="Reading soil samples...")
def _load_samples(site: str):
    return read_samples(ROOT / "Case_studies" / site)


def main() -> None:
    st.set_page_config(page_title="Start 7 · Soil erodibility", page_icon="🪨", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("soil/soil_texture.xls"))
    silt = st.sidebar.slider("Silt (%)", 0, 70, 40, 2)
    clay = st.sidebar.slider("Clay (%)", 0, 60, 20, 2)
    om = st.sidebar.slider("Organic matter (%)", 0.0, 4.0, 2.0, 0.2)
    with st.sidebar.expander("Structure, permeability & VFS"):
        vfs = st.slider("Very fine sand (% of whole soil)", 0, 30, 0, 1)
        structure = st.selectbox("Structure", list(range(1, 5)), index=2, format_func=lambda i: f"{i} · {STRUCTURE[i-1]}")
        perm = st.selectbox("Permeability", list(range(1, 7)), index=3, format_func=lambda i: f"{i} · {PERMEABILITY[i-1]}")

    st.title("Soil erodibility (K)")
    st.markdown("**Which soil resists raindrop impact best?** Adjust texture and organic matter to see how each term builds the RUSLE **K** factor.")

    sand = 100 - silt - clay
    if sand < vfs or silt + vfs > 70:
        st.warning("Check texture: `VFS` must fit within sand (`100 - silt - clay`) and `silt + VFS ≤ 70%`.")
        return

    parts = k_terms(silt, clay, vfs, om, structure, perm)
    k_val = sum(parts)
    ref_k = sum(k_terms(40, 20, 0, 2.0, 3, 4))
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated K", f"{k_val:.4f}", f"{(k_val / ref_k - 1):+.0%} vs reference", delta_color="off")
    m2.metric("Sand remaining", f"{sand:.0f}%")
    m3.metric("Example loss (R=700, LS=2, C=0.15)", f"{700 * k_val * 2 * 0.15:.1f} t/ha/yr")

    left, right = st.columns([1.05, 1.2])
    with left:
        fig_t = go.Figure(
            go.Bar(
                y=["Texture + OM", "Structure", "Permeability"],
                x=list(parts),
                orientation="h",
                marker_color=[PALETTE["sand"], PALETTE["teal"], PALETTE["outlet"]],
                text=[f"{v:+.4f}" for v in parts],
                textposition="outside",
            )
        )
        fig_t.add_vline(x=0, line_color="#4e6370", line_width=1)
        fig_t.update_yaxes(autorange="reversed")
        fig_t.update_layout(title="Signed terms inside K", xaxis_title=UNIT)
        st.plotly_chart(clean_plotly(fig_t, 330), use_container_width=True)

    with right:
        audit, samples = _load_samples(site)
        om_s = np.minimum(4.0, samples["OC"] * 1.724)
        ks = [sum(k_terms(s, c, 0.0, o, st_c, p_c)) for s, c, o, st_c, p_c in zip(samples["silt"], samples["clay"], om_s, samples["S"], samples["Pclass"])]
        fig_s = go.Figure(
            go.Scatter(
                x=samples["X"], y=samples["Y"], mode="markers",
                marker=dict(size=10, color=ks, colorscale="Viridis", showscale=True, colorbar=dict(title="K", len=0.8), line=dict(color="white", width=0.8)),
                text=samples["ID"], customdata=ks,
                hovertemplate="<b>%{text}</b><br>K = %{customdata:.4f}<extra></extra>",
            )
        )
        fig_s.update_yaxes(scaleanchor="x", scaleratio=1)
        fig_s.update_layout(title=f"{site} · {len(samples)} of {len(audit)} usable samples", xaxis_title="Easting (m)", yaxis_title="Northing (m)")
        st.plotly_chart(clean_plotly(fig_s, 330), use_container_width=True)

    st.divider()
    render_checkpoint("Start 7")


if __name__ == "__main__":
    main()
