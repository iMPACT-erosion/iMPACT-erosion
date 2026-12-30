"""Streamlit companion for iMPACT-Test 4: Understanding observed soil erosion."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, clean_plotly, list_sites, render_checkpoint
from iMPACTools.observed_erosion import FEATURES, load_site


@st.cache_data(show_spinner="Loading observed soil loss datasets...")
def _load(site: str):
    return load_site(ROOT / "Case_studies" / site)


def main() -> None:
    st.set_page_config(page_title="Test 4 · Observed erosion", page_icon="🔎", layout="wide")
    apply_theme()

    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", list_sites("topo/dem_catchment.tif"))
    data = _load(site)
    source = st.sidebar.selectbox("Field evidence", list(data.tables))
    feature = st.sidebar.selectbox("Terrain feature", FEATURES)
    df = data.tables[source].dropna(subset=[feature, "Z"])
    corr = float(df[feature].corr(df["Z"])) if len(df) > 2 else np.nan

    st.title("Understanding observed soil erosion")
    st.markdown("**Do field erosion points actually follow slope and curvature?** Always inspect signs, outliers and spatial support before comparing against a model.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Usable points", f"{len(df)}")
    m2.metric("Correlation (r)", f"{corr:+.2f}" if np.isfinite(corr) else "—")
    m3.metric("Negative Z values", f"{int((df['Z'] < 0).sum())}")

    left, right = st.columns([1.15, 1.0])
    with left:
        layer = np.where(data.inside, data.layers[feature], np.nan)
        lo, hi = np.nanpercentile(layer, [2, 98])
        fm = go.Figure(go.Heatmap(z=np.round(layer, 2), colorscale="YlGnBu", zmin=float(lo), zmax=float(hi), showscale=False))
        fm.add_trace(
            go.Scatter(
                x=df["col"], y=df["row"], mode="markers", text=df["ID"], customdata=df["Z"],
                marker=dict(size=10, color=df["Z"], colorscale="RdBu_r", showscale=True, colorbar=dict(title="Z", len=0.8), line=dict(color="white", width=0.8)),
                hovertemplate="<b>%{text}</b><br>Z = %{customdata:.2f}<extra></extra>",
            )
        )
        fm.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
        fm.update_xaxes(visible=False)
        fm.update_layout(title=f"{site} · {source} points on {feature}")
        st.plotly_chart(clean_plotly(fm, 370), use_container_width=True)

    with right:
        sc = go.Figure(
            go.Scatter(
                x=df[feature], y=df["Z"], mode="markers", text=df["ID"],
                marker=dict(size=10, color=PALETTE["teal"], line=dict(color="white", width=0.8)),
                hovertemplate="<b>%{text}</b><br>" + f"{feature}: %{{x:.2f}}<br>Z: %{{y:.2f}}<extra></extra>",
            )
        )
        sc.add_hline(y=0, line_color="#5a6e7a", line_width=0.9)
        sc.update_layout(title=f"Z vs {feature}", xaxis_title=feature, yaxis_title="Observed Z")
        st.plotly_chart(clean_plotly(sc, 370), use_container_width=True)

    st.divider()
    render_checkpoint("Test 4")


if __name__ == "__main__":
    main()
