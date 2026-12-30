"""Simple, visual Streamlit companion for iMPACT-Start 11 (Sediment yield)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, apply_theme, build_budget_zip, render_checkpoint
from iMPACTools import sediment_budget as sb
from iMPACTools.observed_erosion import load_site

# ---------------------------------------------------------------------------
# Presets & pure calculation helpers (tested headlessly without Streamlit)
# ---------------------------------------------------------------------------

TOY_PRESETS = {
    "Balanced slope (default)": ([40.0, 40.0, 20.0], [50.0, 55.0, 60.0], 25, "Middle and lower cells trap part of the soil."),
    "Gentle valley floor (heavy trapping)": ([40.0, 40.0, 20.0], [60.0, 40.0, 15.0], 25, "Flow slows at the foot of the slope, so soil piles up (blue = net gain)."),
    "Steep gully (washes straight out)": ([40.0, 40.0, 20.0], [90.0, 110.0, 130.0], 0, "Fast flow carries every tonne straight to the outlet (SDR = 100%)."),
}


def toy_route(supplies: list[float], caps: list[float], retention_pct: int) -> tuple[pd.DataFrame, dict]:
    rows = []
    incoming = 0.0
    for i, (local, tc) in enumerate(zip(supplies, caps), start=1):
        available = incoming + local
        outgoing = min(available, tc)
        deposit = available - outgoing
        rows.append(
            dict(
                cell=f"Cell {i}",
                incoming=incoming,
                local=local,
                available=available,
                capacity=tc,
                deposit=deposit,
                net_loss=local - deposit,
                outgoing=outgoing,
            )
        )
        incoming = outgoing
    delivered = incoming
    stored = delivered * retention_pct / 100.0
    exported = delivered - stored
    gross = float(sum(supplies))
    return pd.DataFrame(rows), dict(
        gross=gross,
        deposition=float(sum(r["deposit"] for r in rows)),
        delivered=delivered,
        storage=stored,
        exported=exported,
        sdr=100.0 * exported / gross if gross > 0 else 0.0,
    )


def build_sankey(gross: float, deposition: float, storage: float, exported: float, height: int = 290) -> go.Figure:
    """Instant visual story: where every tonne of detached soil goes."""
    delivered = max(0.0, gross - deposition)
    # Show tiny epsilon only if a link would be completely invisible? Better keep exact values.
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=22,
                thickness=22,
                line=dict(color="white", width=1.2),
                label=[
                    f"Detached on hillslopes<br>{gross:.0f} t/yr",
                    f"Trapped on hillslopes<br>{deposition:.0f} t/yr",
                    f"Enters channel<br>{delivered:.0f} t/yr",
                    f"Stored in channel<br>{storage:.0f} t/yr",
                    f"Leaves outlet<br>{exported:.0f} t/yr",
                ],
                color=[
                    PALETTE["accent"],
                    PALETTE["sand"],
                    PALETTE["teal"],
                    PALETTE["channel"],
                    PALETTE["outlet"],
                ],
            ),
            link=dict(
                source=[0, 0, 2, 2],
                target=[1, 2, 3, 4],
                value=[max(0.001, v) if gross > 0 else 0 for v in (deposition, delivered, storage, exported)],
                color=[
                    "rgba(217,155,82,0.45)",
                    "rgba(13,115,103,0.42)",
                    "rgba(155,125,86,0.45)",
                    "rgba(30,82,126,0.50)",
                ],
                hovertemplate="%{source.label} → %{target.label}<extra></extra>",
            ),
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=18, t=12, b=12),
        font=dict(size=12.5),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_toy_bars(df: pd.DataFrame) -> go.Figure:
    """Super clean 3-cell net balance chart: red loses soil, blue gains soil."""
    labels = ["Upper slope", "Mid-slope", "Footslope"]
    vals = df["net_loss"].tolist()
    colors = [PALETTE["source"] if v >= 0 else PALETTE["sink"] for v in vals]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker_color=colors,
            width=0.52,
            text=[f"{v:+.0f} t/yr" for v in vals],
            textposition="outside",
            customdata=np.stack([df["available"], df["capacity"], df["deposit"]], axis=1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Soil arriving + detached: %{customdata[0]:.1f} t/yr<br>"
                "Flow can carry (TC): %{customdata[1]:.1f} t/yr<br>"
                "Deposited here: %{customdata[2]:.1f} t/yr<br>"
                "<b>Net change: %{y:+.1f} t/yr</b><extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0, line_color="#3b4d5a", line_width=1.2)
    lo = min(-10.0, min(vals) * 1.32)
    hi = max(15.0, max(vals) * 1.30)
    fig.update_layout(
        title="Net change per slope section (red = loses soil, blue = gains soil)",
        yaxis_title="t/yr",
        yaxis_range=[lo, hi],
        height=290,
        margin=dict(l=40, r=15, t=42, b=28),
        template="plotly_white",
        showlegend=False,
    )
    return fig


def build_single_map(data, run, layer_name: str, height: int = 410) -> go.Figure:
    high = float(max(1.0, np.nanpercentile(data.gross, 98)))
    if layer_name == "Net loss":
        z, cscale, zmin, zmax, title = run.net, "RdBu_r", -high, high, "Net loss (red loses, blue gains)"
    elif layer_name == "Gross loss":
        z, cscale, zmin, zmax, title = data.gross, "YlOrRd", 0, high, "Gross detachment (always ≥ 0)"
    else:
        z, cscale, zmin, zmax, title = run.deposition, "Blues", 0, high, "Where soil gets trapped"

    fig = go.Figure(
        go.Heatmap(
            z=np.round(z, 2),
            colorscale=cscale,
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(title="t/ha/yr", len=0.82),
            hovertemplate=f"Row %{{y}}, Col %{{x}}<br>{layer_name}: %{{z:+.2f}} t/ha/yr<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
    fig.update_xaxes(visible=False)
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_sdr_curve(ks: list[int], sdrs: list[float], k0: float, current_sdr: float, hold: int) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=sdrs,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(13,115,103,0.10)",
            line=dict(color=PALETTE["teal"], width=2.8),
            hovertemplate="TC₀ = %{x} t/yr → SDR = %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[k0],
            y=[current_sdr],
            mode="markers+text",
            text=[f" {current_sdr:.0f}%"],
            textposition="top center",
            marker=dict(size=13, color=PALETTE["accent"], line=dict(color="white", width=1.8)),
            hovertemplate="Current TC₀ = %{x:g} → SDR = %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Leaves outlet vs capacity (storage = {hold}%)",
        xaxis_title="Carrying capacity TC₀ (t/yr)",
        yaxis_title="Leaves outlet (%)",
        yaxis_range=[0, 108],
        height=240,
        margin=dict(l=45, r=24, t=40, b=35),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def trace_d8_path(data, run, start_idx: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    downstream = dict(zip(data.u.tolist(), data.v.tolist()))
    path = [int(start_idx)]
    guard = 0
    while path[-1] != data.outlet and path[-1] in downstream and guard < 10000:
        path.append(downstream[path[-1]])
        guard += 1
    pr, pc = np.unravel_index(path, data.inside.shape)
    ledger = pd.DataFrame(
        dict(
            step=np.arange(len(path)),
            row=pr,
            col=pc,
            incoming=run.incoming[pr, pc],
            local=np.nan_to_num(data.gross[pr, pc]) * data.ha,
            capacity=run.tc[pr, pc],
            deposit=np.nan_to_num(run.deposition[pr, pc]) * data.ha,
            outgoing=run.flux[pr, pc],
            channel_storage=0.0,
            is_hill=data.hills[pr, pc],
        )
    )
    ledger["available"] = ledger["incoming"] + ledger["local"]
    ledger.loc[len(path) - 1, "channel_storage"] = run.summary["channel_storage"]
    return pr, pc, ledger


def build_path_figures(data, run, pr: np.ndarray, pc: np.ndarray, ledger: pd.DataFrame, frn_df: pd.DataFrame | None) -> tuple[go.Figure, go.Figure]:
    high = float(max(1.0, np.nanpercentile(data.gross, 98)))
    map_fig = go.Figure(
        go.Heatmap(
            z=np.round(run.net, 2),
            colorscale="RdBu_r",
            zmin=-high,
            zmax=high,
            colorbar=dict(title="t/ha/yr", len=0.80),
            hovertemplate="Row %{y}, Col %{x}<br>Net: %{z:+.2f} t/ha/yr<extra></extra>",
        )
    )
    map_fig.add_trace(
        go.Scatter(x=pc, y=pr, mode="lines", name="Flow path", line=dict(color="#ff7a00", width=3.0), hoverinfo="skip")
    )
    map_fig.add_trace(
        go.Scatter(
            x=[int(pc[0])], y=[int(pr[0])], mode="markers", name="Start",
            marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(color="#003b89", width=2.5)),
            hovertemplate=f"Start ({int(pr[0])}, {int(pc[0])})<extra></extra>",
        )
    )
    map_fig.add_trace(
        go.Scatter(
            x=[int(pc[-1])], y=[int(pr[-1])], mode="markers", name="Outlet",
            marker=dict(size=13, color="#111111", symbol="star", line=dict(color="white", width=0.8)),
            hovertemplate=f"Outlet ({int(pr[-1])}, {int(pc[-1])})<extra></extra>",
        )
    )
    if frn_df is not None and not frn_df.empty:
        map_fig.add_trace(
            go.Scatter(
                x=frn_df["col"], y=frn_df["row"], mode="markers", name="Field sites",
                marker=dict(size=7, color="#7b360c", line=dict(color="white", width=0.8)),
                text=frn_df["label"], hovertemplate="%{text}<extra></extra>",
            )
        )
    map_fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False)
    map_fig.update_xaxes(visible=False)
    map_fig.update_layout(
        title="Click any spot on the map to follow its path",
        height=400,
        margin=dict(l=10, r=10, t=38, b=30),
        legend=dict(orientation="h", y=-0.04),
        paper_bgcolor="rgba(0,0,0,0)",
    )

    # Focus profile on hillslope + first 3 channel steps
    keep, chan_seen = [], 0
    for row in ledger.itertuples():
        if not row.is_hill:
            chan_seen += 1
        if chan_seen > 3 and len(keep) > 5:
            break
        keep.append(row.Index)
    prof = ledger.loc[keep].copy()

    prof_fig = go.Figure()
    prof_fig.add_trace(
        go.Scatter(
            x=prof["step"], y=prof["available"], mode="lines+markers",
            name="Soil moving", line=dict(color=PALETTE["teal"], width=2.5), marker=dict(size=6),
            hovertemplate="Step %{x}<br>Moving: %{y:.1f} t/yr<extra></extra>",
        )
    )
    prof_fig.add_trace(
        go.Scatter(
            x=prof["step"], y=np.where(prof["is_hill"], prof["capacity"], np.nan), mode="lines",
            name="Flow capacity (TC)", line=dict(color=PALETTE["accent"], width=2.2, dash="dash"),
            hovertemplate="Step %{x}<br>Capacity: %{y:.1f} t/yr<extra></extra>",
        )
    )
    dep = prof[prof["deposit"] > 1e-6]
    if not dep.empty:
        prof_fig.add_trace(
            go.Scatter(
                x=dep["step"], y=dep["available"], mode="markers",
                name="Trapped here", marker=dict(size=10, color=PALETTE["source"], line=dict(color="white", width=1)),
                text=[f"{v:.1f}" for v in dep["deposit"]],
                hovertemplate="Step %{x}<br>Trapped: %{text} t/yr<extra></extra>",
            )
        )
    prof_fig.update_layout(
        title="Soil moving downhill vs what flow can carry",
        xaxis_title="Steps downhill",
        yaxis_title="t/yr",
        height=400,
        margin=dict(l=45, r=15, t=38, b=35),
        legend=dict(orientation="h", y=-0.16),
        template="plotly_white",
    )
    return map_fig, prof_fig


def build_frn_dumbbell(view: pd.DataFrame, site: str, tracer: str, k0: float) -> go.Figure:
    """Clean dumbbell chart: instantly shows how routing pulls Gross down into Net."""
    ordered = view.sort_values("Net loss").reset_index(drop=True)
    fig = go.Figure()
    for _, row in ordered.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[row["Net loss"], row["Gross"]],
                y=[row["ID"], row["ID"]],
                mode="lines",
                line=dict(color="#c7d6d3", width=2.4),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=ordered["Gross"], y=ordered["ID"], mode="markers", name="Gross (RUSLE, always ≥ 0)",
            marker=dict(size=10, color=PALETTE["sand"], line=dict(color="white", width=1)),
            hovertemplate="<b>%{y}</b><br>Gross: %{x:.1f} t/ha/yr<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["Net loss"], y=ordered["ID"], mode="markers", name="Net (after routing)",
            marker=dict(
                size=10.5,
                color=np.where(ordered["Net loss"] < 0, PALETTE["sink"], PALETTE["teal"]),
                line=dict(color="white", width=1),
            ),
            customdata=ordered["Deposition"],
            hovertemplate="<b>%{y}</b><br>Net: %{x:+.1f} t/ha/yr<br>Deposition: %{customdata:.1f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#3b4d5a", line_width=1.1)
    fig.update_layout(
        title=f"{site} · {tracer} sites: how routing changes each point (TC₀ = {k0:g} t/yr)",
        xaxis_title="Soil rate (t/ha/yr)   ← gains soil  |  loses soil →",
        height=max(380, 22 * len(ordered)),
        margin=dict(l=70, r=20, t=44, b=40),
        legend=dict(orientation="h", y=1.02, x=0),
        template="plotly_white",
    )
    return fig


def build_frn_validation_scatter(view: pd.DataFrame, tracer: str, k0: float, conv: int) -> tuple[go.Figure, float, float]:
    obs = conv * view["Z"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=obs, y=view["Gross"], mode="markers", name="Gross (RUSLE)",
            marker=dict(size=12, color=PALETTE["sand"], symbol="circle-open", line=dict(color=PALETTE["sand"], width=2.2)),
            text=view["ID"],
            hovertemplate="<b>%{text}</b> · Gross (RUSLE)<br>Field: %{x:+.1f} | Model: %{y:+.1f} t/ha/yr<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=obs, y=view["Net loss"], mode="markers", name="Net (routed)",
            marker=dict(size=8.5, color=PALETTE["teal"], line=dict(color="white", width=0.8)),
            text=view["ID"],
            hovertemplate="<b>%{text}</b> · Net (routed)<br>Field: %{x:+.1f} | Model: %{y:+.1f} t/ha/yr<extra></extra>",
        )
    )
    lo = min(float(obs.min()), float(view["Net loss"].min()), 0.0)
    hi = max(float(obs.max()), float(view["Gross"].max()), 1.0) * 1.08
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="grey", dash="dash"), name="1:1 line"))
    fig.add_hline(y=0, line_color="#3b4d5a", line_width=0.8)
    fig.add_vline(x=0, line_color="#3b4d5a", line_width=0.8)
    fig.update_layout(
        title=f"Illustrative check · {tracer} (TC₀ = {k0:g} t/yr)",
        xaxis_title="Assumed field net loss (t/ha/yr)",
        yaxis_title="Modelled rate (t/ha/yr)",
        height=390,
        template="plotly_white",
    )
    g_rmse = float(np.sqrt(np.mean((view["Gross"] - obs) ** 2)))
    n_rmse = float(np.sqrt(np.mean((view["Net loss"] - obs) ** 2)))
    return fig, g_rmse, n_rmse


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _list_sites() -> list[str]:
    base = ROOT / "Case_studies"
    return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "topo" / "dem_catchment.tif").is_file())


@st.cache_data(show_spinner=False)
def _list_sources(site: str) -> dict[str, str | None]:
    options: dict[str, str | None] = {"Default Start 10 baseline": None}
    for path in sorted((ROOT / "iMPACT-Start" / "results").glob(f"{site}_RUSLE_*"), reverse=True):
        for name in ("baseline", "scenario"):
            tif = path / f"{name}.tif"
            if tif.exists():
                options[f"{path.name} · {name}"] = str(tif)
    return options


@st.cache_data(show_spinner="Loading catchment...")
def _load_catchment(site: str, source_path: str | None):
    return sb.load(ROOT, site, Path(source_path) if source_path else None)


@st.cache_data(show_spinner=False)
def _compute_sdr_curve(site: str, source_path: str | None, hold: int) -> tuple[list[int], list[float]]:
    data = _load_catchment(site, source_path)
    ks = [0, 2, 5, 10, 15, 20, 30, 40, 60, 80, 100]
    sdrs = [100.0 * sb.route(data, capacity=k, retention=hold).summary["SDR"] for k in ks]
    return ks, sdrs


@st.cache_data(show_spinner=False)
def _load_frn_tables(site: str) -> dict[str, pd.DataFrame]:
    tables = load_site(ROOT / "Case_studies" / site).tables
    return {k: v for k, v in tables.items() if k in ("Pu", "Cs")}


def main() -> None:
    st.set_page_config(page_title="From gross soil loss to sediment yield", page_icon="💧", layout="wide")
    apply_theme()
    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            background: rgba(13, 115, 103, 0.14) !important;
            border: 1px solid rgba(13, 115, 103, 0.40) !important;
            border-radius: 14px;
            padding: 14px 18px;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
            color: inherit !important;
        }
        .impact-hero {
            background: rgba(13, 115, 103, 0.12) !important;
            border: 1px solid rgba(13, 115, 103, 0.35) !important;
            color: inherit !important;
        }
        .impact-callout {
            background: rgba(13, 115, 103, 0.14) !important;
            border-left: 4px solid #0d7367 !important;
            color: inherit !important;
        }
        .impact-warn {
            background: rgba(207, 90, 32, 0.16) !important;
            border-left: 4px solid #cf5a20 !important;
            color: inherit !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Minimal, friendly sidebar
    st.sidebar.markdown("**Controls**")
    site = st.sidebar.selectbox("Orchard", _list_sites(), index=0)
    k0 = st.sidebar.slider("How fast flow carries soil (TC₀)", 0.0, 100.0, 20.0, 2.0, help="Low = lots of soil trapped · High = most soil leaves")
    hold = st.sidebar.slider("Stays in channel (%)", 0, 100, 0, 5, help="Share of delivered soil stored before the outlet")
    with st.sidebar.expander("Advanced input"):
        sources = _list_sources(site)
        source_label = st.selectbox("Gross loss map", list(sources))
        source_path = sources[source_label]

    data = _load_catchment(site, source_path)
    run = sb.route(data, capacity=k0, retention=hold)
    d = run.summary

    st.title("From gross soil loss to sediment yield")
    st.markdown("**100 tonnes of soil detach on a hillslope. Does all 100 reach the river?** Move the controls and watch where soil stops along the way.")

    tab_idea, tab_map, tab_path, tab_field = st.tabs(
        ["1 · The core idea", "2 · Where soil stops", "3 · Follow a path", "4 · Field check (FRN)"]
    )

    # ------------------------------------------------------------------ Tab 1
    with tab_idea:
        st.markdown("**Pick a slope scenario** and watch how the exact same 100 t/yr splits between hillslopes, channel and outlet.")
        preset_name = st.radio("Scenario", list(TOY_PRESETS), horizontal=True, label_visibility="collapsed")
        base_sup, base_cap, base_ret, story = TOY_PRESETS[preset_name]

        c_a, c_b = st.columns(2)
        with c_a:
            scale = st.slider("Flow strength", 0.3, 2.0, 1.0, 0.1, help="Lower = weaker flow (more trapping)")
        with c_b:
            toy_hold = st.slider("Channel trapping (%)", 0, 80, base_ret, 5)

        supplies = base_sup
        caps = [round(v * scale, 1) for v in base_cap]
        with st.expander("Fine-tune individual slope sections (optional)"):
            x1, x2, x3 = st.columns(3)
            supplies = [
                x1.number_input("Upper supply", 0, 100, int(base_sup[0]), 5),
                x2.number_input("Mid supply", 0, 100, int(base_sup[1]), 5),
                x3.number_input("Foot supply", 0, 100, int(base_sup[2]), 5),
            ]
            y1, y2, y3 = st.columns(3)
            caps = [
                y1.number_input("Upper capacity", 0, 200, int(round(base_cap[0] * scale)), 5),
                y2.number_input("Mid capacity", 0, 200, int(round(base_cap[1] * scale)), 5),
                y3.number_input("Foot capacity", 0, 200, int(round(base_cap[2] * scale)), 5),
            ]

        toy_df, toy_sum = toy_route(supplies, caps, toy_hold)
        left, right = st.columns([1.25, 1.0])
        with left:
            st.plotly_chart(build_sankey(toy_sum["gross"], toy_sum["deposition"], toy_sum["storage"], toy_sum["exported"]), use_container_width=True)
        with right:
            st.plotly_chart(build_toy_bars(toy_df), use_container_width=True)

        st.markdown(
            f"<div class='impact-callout'>{story} "
            f"Right now <strong>{toy_sum['sdr']:.0f}%</strong> of the detached soil leaves the outlet "
            f"(<strong>{toy_sum['exported']:.0f} of {toy_sum['gross']:.0f} t/yr</strong>).</div>",
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------ Tab 2
    with tab_map:
        m1, m2, m3 = st.columns(3)
        m1.metric("Detached on hillslopes", f"{d['gross']:.0f} t/yr")
        m2.metric("Trapped before outlet", f"{d['deposition'] + d['channel_storage']:.0f} t/yr")
        m3.metric("Leaves outlet (SDR)", f"{100 * d['SDR']:.0f}%", f"{d['yield_t_yr']:.0f} t/yr", delta_color="off")

        map_col, flow_col = st.columns([1.15, 1.0])
        with map_col:
            view_layer = st.radio("Map view", ["Net loss", "Gross loss", "Trapped soil"], horizontal=True, label_visibility="collapsed")
            st.plotly_chart(build_single_map(data, run, view_layer), use_container_width=True)
        with flow_col:
            st.plotly_chart(
                build_sankey(d["gross"], d["deposition"], d["channel_storage"], d["yield_t_yr"], height=230),
                use_container_width=True,
            )
            ks, sdrs = _compute_sdr_curve(site, source_path, hold)
            st.plotly_chart(build_sdr_curve(ks, sdrs, k0, 100.0 * d["SDR"], hold), use_container_width=True)

        n_sink = int(np.sum(data.active & (run.net < -1e-6)))
        n_active = int(data.active.sum())
        st.markdown(
            f"<div class='impact-callout'>On <strong>{site}</strong>, <strong>{n_sink:,} cells "
            f"({100 * n_sink / n_active:.1f}%)</strong> gain more soil than they lose (shown in blue). "
            "Try moving <strong>Stays in channel (%)</strong> in the sidebar: notice how the outlet total drops while the hillslope map stays unchanged.</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Download maps & budget summary"):
            st.download_button(
                "Download GeoTIFFs + budget.csv (.zip)",
                data=build_budget_zip(data, run, k0, hold),
                file_name=f"{site}_Budget_TC{int(k0)}_S{hold}.zip",
                mime="application/zip",
            )

    # ------------------------------------------------------------------ Tab 3
    with tab_path:
        frn_tables = _load_frn_tables(site)
        frn_rows = [
            dict(label=f"{tk} · {row.ID}", idx=int(np.ravel_multi_index((row.row, row.col), data.inside.shape)), row=int(row.row), col=int(row.col))
            for tk, frame in frn_tables.items()
            for row in frame.itertuples()
            if data.active[row.row, row.col]
        ]
        frn_df = pd.DataFrame(frn_rows)
        jumps = {
            "Highest erosion cell": int(np.nanargmax(data.gross)),
            "Most trapped soil": int(np.nanargmax(np.where(data.active, run.deposition, np.nan))),
        }
        if np.nanmin(run.net) < 0:
            jumps["Biggest net gain (blue)"] = int(np.nanargmin(run.net))
        for item in frn_rows:
            jumps[item["label"]] = item["idx"]

        c1, c2 = st.columns([2.2, 1.0])
        chosen = c1.selectbox("Start from (or click the map)", list(jumps))
        show_frn = c2.checkbox("Show field sites", value=True)

        start_idx = st.session_state.get("clicked_cell_idx", jumps[chosen])
        if st.session_state.get("last_jump_label") != chosen:
            start_idx = jumps[chosen]
            st.session_state["last_jump_label"] = chosen
            st.session_state["clicked_cell_idx"] = start_idx

        pr, pc, ledger = trace_d8_path(data, run, start_idx)
        mfig, pfig = build_path_figures(data, run, pr, pc, ledger, frn_df if show_frn else None)

        left, right = st.columns([1.1, 1.0])
        with left:
            event = st.plotly_chart(mfig, use_container_width=True, on_select="rerun", selection_mode="points", key="path_map")
            pts = (event or {}).get("selection", {}).get("points", []) if isinstance(event, dict) else getattr(getattr(event, "selection", None), "points", [])
            if pts:
                cr, cc = int(round(pts[0]["y"])), int(round(pts[0]["x"]))
                if 0 <= cr < data.inside.shape[0] and 0 <= cc < data.inside.shape[1] and data.inside[cr, cc]:
                    nid = int(np.ravel_multi_index((cr, cc), data.inside.shape))
                    if nid != st.session_state.get("clicked_cell_idx"):
                        st.session_state["clicked_cell_idx"] = nid
                        st.rerun()
        with right:
            st.plotly_chart(pfig, use_container_width=True)

        n_trapped = int((ledger["deposit"] > 1e-6).sum())
        st.markdown(
            f"<div class='impact-callout'>Starting at cell <strong>({int(pr[0])}, {int(pc[0])})</strong>, "
            f"soil takes <strong>{len(ledger) - 1} steps</strong> to reach the outlet and hits "
            f"<strong>{n_trapped} trapping point(s)</strong> (red dots where moving soil exceeds capacity).</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Show step-by-step table"):
            st.dataframe(ledger.drop(columns=["is_hill"]).round(2), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------ Tab 4
    with tab_field:
        frn_tables = _load_frn_tables(site)
        f1, f2 = st.columns([1, 1.6])
        tracer = f1.selectbox("Field tracer", list(frn_tables))
        mode = f2.radio("View", ["How routing shifts each site", "Compare with field Z values"], horizontal=True)

        sites_df = frn_tables[tracer]
        rc = (sites_df["row"].to_numpy(), sites_df["col"].to_numpy())
        ok = data.active[rc]
        view = sites_df.loc[ok, ["ID", "row", "col", "Z"]].copy().reset_index(drop=True)
        run_frn = sb.route(data, capacity=k0, retention=0)
        view["Gross"] = data.gross[rc][ok]
        view["Deposition"] = run_frn.deposition[rc][ok]
        view["Net loss"] = run_frn.net[rc][ok]

        if mode == "How routing shifts each site":
            st.plotly_chart(build_frn_dumbbell(view, site, tracer, k0), use_container_width=True)
            n_neg = int((view["Net loss"] < 0).sum())
            st.markdown(
                f"<div class='impact-callout'>Orange dots show <strong>Gross loss</strong> (always ≥ 0). "
                f"Teal/blue dots show <strong>Net loss after routing</strong>. At <code>TC₀ = {k0:g} t/yr</code>, "
                f"<strong>{n_neg} of {len(view)}</strong> sites flip to net gain (blue).</div>",
                unsafe_allow_html=True,
            )
        else:
            sign_label = st.radio(
                "Assume positive field Z means:",
                ["Net loss (+ erosion)", "Net gain (+ deposition)"],
                horizontal=True,
            )
            conv = 1 if "loss" in sign_label else -1
            sc_fig, g_rmse, n_rmse = build_frn_validation_scatter(view, tracer, k0, conv)
            st.plotly_chart(sc_fig, use_container_width=True)
            st.markdown(
                f"<div class='impact-warn'><strong>Illustrative check only:</strong> "
                f"verify the sign convention, spatial support and time period of <code>{tracer}</code> before validating. "
                f"Under this hypothesis, Gross RMSE = <strong>{g_rmse:.1f}</strong> vs Net RMSE = <strong>{n_rmse:.1f} t/ha/yr</strong>.</div>",
                unsafe_allow_html=True,
            )

        with st.expander("Show sampled site table"):
            st.dataframe(view.round(2), use_container_width=True, hide_index=True)

    with st.expander("Model equation & limitations"):
        st.markdown(
            """
            - **Sediment Delivery Ratio:** $\\mathrm{SDR} = \\text{outlet yield} / \\text{gross supply}$
            - **Transport capacity:** $TC_i = TC_0 \\cdot A_i^{0.7} \\cdot S_i / 0.10$ (`t/yr`)
            - **Scope:** annual average D8 routing with uniform reach-scale channel storage. Storms, `Dinf` dispersion, gullies and tillage redistribution are outside this teaching model.
            """
        )

    st.divider()
    render_checkpoint("Start 11")


if __name__ == "__main__":
    main()
