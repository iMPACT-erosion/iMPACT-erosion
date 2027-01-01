"""Test 3 · Interpolation sensitivity using the notebook's IDW experiments."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from iMPACTools import interpolation_uncertainty as iu
from iMPACTools.rusle_viewer import _layer
from iMPACTools.spatial_interpolation import idw, loocv_idw


def adapt(data, units):
    return SimpleNamespace(frame=data.frame, points=data.frame[["row","col"]].to_numpy(int),
                           coords=data.points, values=data.values, mask=data.valid, grid=data.grid,
                           site=data.site, xi=data.xi, dem=data.dem if units=="m" else None,
                           variable={"m":"Practice_elevation","K":"K_factor","Z":"Z"}[units])


def checks(data, powers, base):
    tested = sorted(set([*powers,base,2.]))
    stats = loocv_idw(data.coords,data.values,tested)
    table = data.frame.copy()
    estimates = {}
    for p in tested:
        estimates[p] = data.values - np.asarray(stats[p]["residuals"])
        table[f"prediction_p{p:g}"] = estimates[p]
    table["absolute_error_p2"] = abs(table.prediction_p2-table.Z)
    table["power_sd"] = np.std([estimates[p] for p in powers],axis=0)
    table["absolute_error"] = abs(estimates[base]-data.values)
    metrics = pd.DataFrame([dict(Power=p, MAE=stats[p]["mae"], RMSE=stats[p]["rmse"]) for p in tested])
    return table,metrics


def run(data,powers,keep,repeats,seed,base):
    draws,subsets = iu.ensemble(data,powers,keep,repeats,seed)
    means = draws.mean(axis=1)
    within = draws.var(axis=1).mean(axis=0)
    between = means.var(axis=0)
    total = draws.var(axis=(0,1))
    if not np.allclose(within+between,total,atol=1e-14):
        raise ArithmeticError("Variance components do not balance.")
    layers = {key:iu.raster(data,v) for key,v in dict(
        mean=means.mean(axis=0),total_sd=np.sqrt(total),
        power_sd=np.sqrt(within),sample_sd=np.sqrt(between)).items()}
    errors,metrics = checks(data,powers,base)
    eligible = data.mask.copy()
    eligible[tuple(data.points.T)] = False
    return dict(layers=layers, subsets=subsets, errors=errors, metrics=metrics,eligible=eligible,
                settings=dict(site=data.site,variable=data.variable,powers=str(list(powers)),
                              retained=subsets.shape[1],subsets=len(subsets),seed=seed,base_power=base))


def inspector(data,layer,cell,units,digits,maximum=None):
    if maximum is None:
        low,high,palette = data.values.min(),data.values.max(),"YlGnBu"
    else:
        low,high,palette = 0.,maximum,"YlOrRd"
    out = _layer(layer,palette,units,low,max(high,low+1e-12),digits)
    out.update(width=data.mask.shape[1],height=data.mask.shape[0],cell=int(cell),
               x=data.points[:,1].tolist(),y=data.points[:,0].tolist(),
               values={str(i):f"{layer.flat[i]:.{digits}f}" if np.isfinite(layer.flat[i])
                       else "No estimate" for i in np.flatnonzero(data.mask)})
    return out


def example():
    fig = go.Figure()
    for label,values,y in [("A",[3.9,4,4.1],1),("B",[6,7,8],0)]:
        fig.add_scatter(x=values,y=[y]*3,mode="markers",marker=dict(color="#159681",size=12),
                        hovertemplate=label+" · estimate %{x}<extra></extra>")
    fig.add_vline(x=7,line_dash="dash",line_color="#df8440")
    fig.update_xaxes(range=[3,9],dtick=1,fixedrange=True)
    fig.update_yaxes(range=[-.5,1.5],tickvals=[0,1],ticktext=["B","A"],fixedrange=True)
    return fig.update_layout(height=160,margin=dict(t=8,b=16,l=10,r=10),showlegend=False)


def influence(data,index,base):
    keep = np.arange(len(data.values))!=index
    full = idw(data.coords,data.values,data.xi,base)
    reduced = idw(data.coords[keep],data.values[keep],data.xi,base)
    impact = iu.raster(data,abs(full-reduced))
    fig = go.Figure(go.Heatmap(z=impact,colorscale="YlOrRd",zmin=0,
                    colorbar=dict(orientation="h",thickness=9),hovertemplate="Change %{z:.5g}<extra></extra>"))
    for chosen,points in [(False,data.points[keep]),(True,data.points[[index]])]:
        fig.add_scatter(x=points[:,1],y=points[:,0],mode="markers",hoverinfo="skip",
                        marker=dict(size=16 if chosen else 6,color="#ef4771" if chosen else "#175269",
                                    symbol="circle-open" if chosen else "circle",line=dict(width=2)))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False,scaleanchor="x",autorange="reversed")
    return fig.update_layout(height=320,showlegend=False,margin=dict(t=4,l=4,b=5,r=4)),np.nanmax(impact)


def archive(data,result,metadata):
    buf = BytesIO()
    name = f"{data.site}_{data.variable}_IDW_Streamlit"
    settings = dict(result["settings"],**metadata)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/name
        iu.export(folder,data,dict(result,settings=settings),result["errors"])
        result["metrics"].to_csv(folder/"power_checks.csv",index=False)
        with ZipFile(buf,"w",ZIP_DEFLATED) as out:
            for path in folder.iterdir():
                out.write(path,path.relative_to(tmp))
    return name+".zip",buf.getvalue()
