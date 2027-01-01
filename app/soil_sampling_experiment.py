"""Equal-budget field plans and a shared elevation check for Test 1."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial import cKDTree

from field_viewer import viewer
from iMPACTools.rusle_viewer import _layer
from iMPACTools import sampling_design as sd
from iMPACTools.spatial_interpolation import idw


def challenge(data, result):
    used = np.unique(np.concatenate(list(result["designs"].values())))
    test = np.setdiff1d(np.arange(len(data.X)), used)
    if not len(test):
        raise ValueError("Reduce the sample budget to leave common test cells.")
    z = data.dem[data.valid]
    errors, scores = {}, {}
    for method, idx in result["designs"].items():
        pred = idw(data.coords[idx], z[idx], tuple(data.coords[test].T), power=2)
        e = errors[method] = pred - z[test]
        scores[method] = {"MAE (m)":abs(e).mean(), "RMSE (m)":np.sqrt(np.mean(e**2))}
    return test, errors, pd.DataFrame.from_dict(scores, orient="index")


def archive(data, result, method, scores):
    settings = result["settings"]
    name = f"{data.site}_Sampling_{method}_{settings['n']}_seed{settings['seed']}"
    buffer = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/name
        sd.export(folder, data, result, method, scores)
        with ZipFile(buffer, "w", ZIP_DEFLATED) as out:
            for path in folder.iterdir():
                out.write(path, path.relative_to(tmp))
    return name+".zip", buffer.getvalue()


def illustration():
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=.06, subplot_titles=("Plan A","Plan B"))
    terrain = np.zeros((5,6))
    terrain[:,4:] = 1
    for i, xs, ys in [(1,[0,1,2,3,1,2],[0,2,1,3,4,3]),(2,[0,2,4,1,3,5],[1,1,1,3,3,3])]:
        fig.add_trace(go.Heatmap(z=terrain, colorscale=["#99d6bf","#d9934e"], showscale=False,
                                 xgap=2, ygap=2, hoverinfo="skip"),row=1,col=i)
        fig.add_trace(go.Scatter(x=xs,y=ys,mode="markers",marker=dict(size=12,color="#152c42",
                                  line=dict(color="white",width=1.5)),hoverinfo="skip"),row=1,col=i)
    fig.update_xaxes(visible=False, fixedrange=True, range=[-.5,5.5])
    fig.update_yaxes(visible=False, fixedrange=True, range=[-.5,4.5])
    return fig.update_layout(height=190, margin=dict(t=32,b=4,l=0,r=0),showlegend=False)


def terrain_map(data, values, units, scale, limit=None):
    layer = np.full(data.valid.shape, np.nan)
    layer[data.valid] = values
    fig = go.Figure(go.Heatmap(z=layer, colorscale=scale,
        zmin=-limit if limit else None, zmax=limit,
        colorbar=dict(orientation="h",thickness=10,len=.8,y=-.06,title=units),
        hovertemplate="%{z:.2f} "+units+"<extra></extra>",hoverongaps=False))
    fig.update_xaxes(visible=False,range=[data.cols.min()-6,data.cols.max()+6])
    fig.update_yaxes(visible=False,scaleanchor="x",range=[data.rows.max()+6,data.rows.min()-6])
    return fig.update_layout(height=390,margin=dict(t=4,l=4,b=10,r=4),showlegend=False,
                             plot_bgcolor="rgba(0,0,0,0)",clickmode="event+select")


def distribution(values, idx):
    edges = np.linspace(values.min(), values.max(), 11)
    labels = [f"{a:.1f}–{b:.1f}" for a,b in zip(edges,edges[1:])]
    fig = go.Figure()
    for name, v, color in [("Hillslopes",values,"#229989"),("Samples",values[idx],"#df8440")]:
        fig.add_bar(x=labels,y=np.histogram(v,edges)[0]*100/len(v),name=name,marker_color=color,
                    hovertemplate="%{x} · %{y:.1f}%<extra></extra>")
    return fig.update_layout(height=320,margin=dict(t=10,b=10,l=5,r=5),legend=dict(orientation="h"),
                             yaxis_title="Share (%)",xaxis_tickangle=-45)


def gaps(data, idx):
    return cKDTree(data.coords[idx]).query(data.coords)[0]


def plan_layer(data, values, units, palette, points, focus):
    r,c = data.rows.min(),data.cols.min()
    layer = np.full(data.valid.shape,np.nan)
    layer[data.valid] = values
    layer = layer[r:data.rows.max()+1,c:data.cols.max()+1]
    result = _layer(layer,palette,units,values.min(),values.max(),1)
    result.update(width=layer.shape[1],height=layer.shape[0],focus=focus,
                  x=(points.col-c).tolist(),y=(points.row-r).tolist(),
                  values={str(i):f"{layer.flat[i]:.2f}" for i in np.flatnonzero(np.isfinite(layer))})
    return result
