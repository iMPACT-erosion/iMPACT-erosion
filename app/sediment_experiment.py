"""Simple, visual Streamlit companion for iMPACT-Start 11 (Sediment yield)."""

from __future__ import annotations

from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.graph_objects as go


from ui import PALETTE, ROOT
from iMPACTools import sediment_budget as sb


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
        sdr=100.0 * exported / gross if gross > 0 else np.nan,
    )


def build_sankey(gross: float, deposition: float, storage: float, exported: float, height: int = 290) -> go.Figure:
    """Instant visual story: where every tonne of detached soil goes."""
    delivered = max(0.0, gross - deposition)
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=22,
                thickness=22,
                line=dict(color="white", width=1.2),
                label=[
                    f"Detached on hillslopes<br>{gross:,.1f} t/yr",
                    f"Trapped on hillslopes<br>{deposition:,.1f} t/yr",
                    f"Enters channel<br>{delivered:,.1f} t/yr",
                    f"Stored in channel<br>{storage:,.1f} t/yr",
                    f"Leaves outlet<br>{exported:,.1f} t/yr",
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
                value=[v for v in (deposition, delivered, storage, exported)],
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
            text=[f"{v:+.1f} t/yr" for v in vals],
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
        yaxis_title="t/yr",
        yaxis_range=[lo, hi],
        height=290,
        margin=dict(l=40, r=15, t=42, b=28),
        template="plotly_white",
        showlegend=False,
    )
    return fig


def frame_orchard(fig, data):
    rows, cols = np.where(data.inside)
    fig.update_xaxes(range=[int(cols.min())-6, int(cols.max())+6], visible=False)
    fig.update_yaxes(range=[int(rows.max())+6, int(rows.min())-6],
                     scaleanchor="x", scaleratio=1, visible=False)


def build_single_map(data, run, layer_name, signed, height=350) -> go.Figure:
    high = float(max(1.0, np.nanpercentile(data.gross, 98)))
    if layer_name in signed:
        z = signed[layer_name]
        high = max(1., np.nanpercentile([np.abs(x[data.active]) for x in signed.values()], 98))
        cscale, zmin, zmax = "RdBu_r", -high, high
    else:
        gross = layer_name == "Gross loss"
        z = data.gross if gross else run.deposition
        cscale, zmin, zmax = ("YlOrRd" if gross else "Blues"), 0, high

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
    frame_orchard(fig, data)
    fig.update_layout(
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
    rows, cols = np.where(data.active)
    map_fig.add_trace(go.Scattergl(
        x=cols, y=rows, mode="markers", marker=dict(size=4, color="rgba(0,0,0,0.01)"),
        showlegend=False, customdata=run.net[rows, cols],
        hovertemplate="(%{y}, %{x}) · %{customdata:+.2f} t/ha/yr<extra></extra>"))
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
    frame_orchard(map_fig, data)
    map_fig.update_layout(
        height=400,
        margin=dict(l=10, r=10, t=38, b=30),
        legend=dict(orientation="h", y=-0.04),
        paper_bgcolor="rgba(0,0,0,0)",
    )

    # Channel inflows can dwarf the hillslope fluxes and hide deposition.
    prof = ledger.loc[ledger.is_hill].copy()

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
            x=prof["step"], y=np.where(prof["is_hill"], prof["capacity"], np.nan), mode="lines+markers",
            name="Capacity", line=dict(color=PALETTE["accent"], width=2.2, dash="dash"),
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
        xaxis_title="Steps downhill",
        yaxis_title="t/yr",
        height=400,
        margin=dict(l=45, r=15, t=38, b=35),
        legend=dict(orientation="h", y=-0.16),
        template="plotly_white",
    )
    return map_fig, prof_fig


def build_frn_dumbbell(view: pd.DataFrame) -> go.Figure:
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
            x=ordered["Gross"], y=ordered["ID"], mode="markers", name="Gross",
            marker=dict(size=10, color=PALETTE["sand"], line=dict(color="white", width=1)),
            hovertemplate="<b>%{y}</b><br>Gross: %{x:.1f} t/ha/yr<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["Net loss"], y=ordered["ID"], mode="markers", name="Water",
            marker=dict(
                size=10.5,
                color=np.where(ordered["Net loss"] < 0, PALETTE["sink"], PALETTE["teal"]),
                line=dict(color="white", width=1),
            ),
            customdata=ordered["Deposition"],
            hovertemplate="<b>%{y}</b><br>Net: %{x:+.1f} t/ha/yr<br>Deposition: %{customdata:.1f}<extra></extra>",
        )
    )
    fig.add_scatter(x=ordered["Combined"], y=ordered["ID"], mode="markers",
                    name="Combined", marker=dict(symbol="diamond", color="#a470dd", size=9),
                    hovertemplate="%{y} · Combined %{x:+.2f} t/ha/yr<extra></extra>")
    fig.update_yaxes(type="category")
    fig.add_vline(x=0, line_color="#3b4d5a", line_width=1.1)
    fig.update_layout(
        xaxis_title="Net gain ← t/ha/yr → loss",
        height=max(380, 22 * len(ordered)),
        margin=dict(l=70, r=20, t=44, b=40),
        legend=dict(orientation="h", y=1.02, x=0),
        template="plotly_white",
    )
    return fig

def files(site, kind, names):
    options = {}
    for folder in sorted((ROOT/"iMPACT-Start"/"results").glob(f"{site}_{kind}_*"), reverse=True):
        for name in names:
            path = folder / (name + ".tif")
            if path.is_file():
                options[f"{folder.name} · {name}"] = path
    return options


def set_water(data, rates, source):
    from copy import copy
    data = copy(data)
    if rates.shape != data.hills.shape:
        raise ValueError("Check the Start 10 grid.")
    data.active = data.hills & np.isfinite(rates)
    if not data.active.any() or np.any(rates[data.active] < 0):
        raise ValueError("Check Start 10 hillslope rates.")
    data.gross = np.where(data.active, rates, np.nan)
    data.source = source
    return data


def package(data, run, k, hold, tillage, combined, source, tracer, sign, sites):
    buf = BytesIO()
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / f"{data.site}_Sediment_Streamlit"
        sb.save(dest, data, run, k, hold)
        sb.save_comparison(dest, data, run, tillage, combined, None, tracer, sign, sites)
        for name in ("budget.csv", "FRN_pairs.csv"):
            table = pd.read_csv(dest/name, dtype={"ID":str})
            table["tillage_source"] = source
            table.to_csv(dest/name, index=False)
        with ZipFile(buf, "w", ZIP_DEFLATED) as z:
            for path in dest.iterdir():
                z.write(path, path.relative_to(tmp))
    return buf.getvalue()


def scatter(view):
    fig = go.Figure()
    for col, colour in zip(("Gross","Water","Combined"), ("#cf8738","#219987","#a470dd")):
        fig.add_scatter(x=view["Assumed FRN"], y=view[col], name=col, mode="markers",
                        text=view.ID, marker=dict(size=9, color=colour),
                        hovertemplate="%{text} · field %{x:.2f} · model %{y:.2f}")
    values = view[["Gross","Water","Combined","Assumed FRN"]].to_numpy()
    ends = [min(0., values.min()), max(1., values.max())]
    fig.add_scatter(x=ends,y=ends,mode="lines",line=dict(color="grey",dash="dash"),name="Agreement")
    fig.update_layout(xaxis_title="Assumed field loss (t/ha/yr)", yaxis_title="Model (t/ha/yr)",
                      legend=dict(orientation="h"), height=390, margin=dict(t=10))
    return fig
