"""Test 6 · paired comparisons on the teaching subset of field sites."""
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT
from iMPACTools import frn_performance as frn
from iMPACTools.catchment_maps import load_rusle_maps


@st.cache_data(max_entries=4, show_spinner="Checking western field locations…")
def samples(site, source):
    folder = ROOT / "Case_studies" / site
    orchard = frn.observed_erosion.load_site(folder)
    maps = load_rusle_maps(folder)
    return frn.western_samples(orchard, maps, source)


@st.cache_data(max_entries=4, show_spinner="Rebuilding the Test 4 reference…")
def snapshot(site, source):
    orchard = frn.observed_erosion.load_site(ROOT / "Case_studies" / site)
    return frn.observed_budget.sample_run(ROOT, orchard, samples(site, source), None)[0]


@st.cache_data(max_entries=4, show_spinner="Reconstructing the default Test 5 years…")
def history(site, source):
    maps = load_rusle_maps(ROOT / "Case_studies" / site)
    return frn.default_history(ROOT, site, maps, samples(site, source))


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    r = np.corrcoef(y, p)[0, 1] if np.ptp(y) and np.ptp(p) else np.nan
    nse = 1 - e @ e / np.sum((y - y.mean())**2) if np.ptp(y) else np.nan
    return {"Bias": e.mean(), "MAE": abs(e).mean(), "RMSE": np.sqrt((e**2).mean()),
            "r": r, "r²": r**2, "NSE": nse}


def assess(points, sign, key, limit):
    frame = points.copy()
    models = frame[list(frn.LABELS)]
    table = models.rank().corrwith(frame.Z.rank()).to_frame("rho_raw_Z")
    if sign:
        y = frame["assumed_FRN"] = sign * frame.Z
        table = table.join(pd.DataFrame({k: scores(y, p) for k, p in models.items()}).T)
        table["Missed"] = (models <= limit).mul(y > limit, axis=0).sum()
        table["Extra"] = (models > limit).mul(y <= limit, axis=0).sum()
        frame["error"] = frame[key] - y
        frame["missed"] = (frame[key] <= limit) & (y > limit)
        frame["extra"] = (frame[key] > limit) & (y <= limit)
        frame["delta_abs_error"] = abs(frame.combined_mean - y) - abs(frame.Combined - y)
    return frame, table


def map_sites(frame, key, i):
    values = frame[key]
    bound = max(1e-8, values.abs().max())
    fig = go.Figure()
    fig.add_scatter(x=frame.X, y=frame.Y, mode="markers", text=frame.ID.astype(str),
                    marker=dict(size=12, color=values, colorscale="RdBu_r", cmin=-bound, cmax=bound,
                                line=dict(width=1, color="#888")),
                    hovertemplate="%{text} · %{marker.color:.2f} t/ha/yr<extra></extra>")
    fig.add_scatter(x=[frame.X[i]], y=[frame.Y[i]], mode="markers", hoverinfo="skip",
                    marker=dict(size=21, symbol="circle-open", color="#ed4474", line=dict(width=3)))
    fig.update_layout(height=300, margin=dict(l=5,r=5,t=10,b=5), showlegend=False,
                      xaxis_title="Easting (m)", yaxis_title="Northing (m)", yaxis_scaleanchor="x")
    return fig


def export(frame, table, settings):
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr("points.csv", frame.to_csv(index=False))
        z.writestr("metrics.csv", table.rename(index=frn.LABELS).to_csv(index_label="Model"))
        z.writestr("settings.csv", pd.DataFrame([settings]).to_csv(index=False))
    return buf.getvalue()
