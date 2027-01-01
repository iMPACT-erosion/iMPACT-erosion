"""Inputs, diagnostics and notebook-compatible exports for Test 2."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from iMPACTools import interpolation_lab as lab
from iMPACTools.rusle_viewer import _layer


def load(folder, path, plan, mode):
    if plan is not None:
        # Use the same ID/X/Y/Z checks as a field workbook, entirely in memory.
        path = BytesIO()
        path.name = "Test1_plan.xlsx"
        plan.to_excel(path, index=False)
        path.seek(0)
    with pd.ExcelFile(path) as book:
        sheet = book.sheet_names[0]
    return lab.load(folder, path, sheet, mode)


def compare(data, power, model, scale):
    args = (power,model,scale,12)
    maps = {}
    for method in lab.NAMES:
        layer = np.full(data.valid.shape,np.nan)
        layer[data.valid] = lab.predict(method,data.points,data.values,data.xi,*args)
        maps[method] = layer
    table,scores = lab.cross_validate(data,*args)
    scores["Map coverage (%)"] = [100*np.isfinite(z[data.valid]).mean() for z in maps.values()]
    settings = dict(site=data.site,file=data.path.name,sheet=data.sheet,mode=data.mode,
                    power=power,variogram=model,scale_m=scale,bins=12,sill=max(np.var(data.values),1e-12))
    if data.mode == lab.DEMO:
        mask = data.valid.copy()
        mask[data.frame.row,data.frame.col] = False
        for z in maps.values():
            mask &= np.isfinite(z)
        scores["Unsampled cells"] = int(mask.sum())
        if mask.any():
            scores["Cell RMSE (m)"] = [np.sqrt(np.mean((z[mask]-data.dem[mask])**2)) for z in maps.values()]
    return dict(grid=data.grid,maps=maps,predictions=table,scores=scores,settings=settings)


def package(result, method, design):
    settings = dict(result["settings"],chosen_method=method)
    if design:
        settings.update({"plan_"+k:v for k,v in design.items()})
    name = f"{settings['site']}_Interpolation_{Path(settings['file']).stem}_{method}"
    buf = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/name
        lab.save_run(folder,dict(result,settings=settings))
        with ZipFile(buf,"w",ZIP_DEFLATED) as z:
            for path in folder.iterdir():
                z.write(path,path.relative_to(tmp))
    return name+".zip",buf.getvalue()


def layer(data, values, units, digits, cell):
    low,high = data.values.min(),data.values.max()
    payload = _layer(values,"YlGnBu",units,low,max(high,low+1e-9),digits)
    # Keep uncovered cells selectable even when the displayed layer has gaps.
    payload.update(width=data.valid.shape[1],height=data.valid.shape[0],cell=int(cell),
                   x=data.frame.col.tolist(),y=data.frame.row.tolist(),
                   values={str(i):f"{values.flat[i]:.{digits}f}" if np.isfinite(values.flat[i])
                           else "No estimate" for i in np.flatnonzero(data.valid)})
    return payload


def neighbours(power, distance):
    weights = np.array([distance,40-distance],float)**(-float(power))
    weights /= weights.sum()
    estimate = weights @ [2.,8.]
    fig = go.Figure()
    for x,value,label,w,color in [(0,2,"A",weights[0],"#159681"),(40,8,"B",weights[1],"#cd763c")]:
        fig.add_scatter(x=[x,distance],y=[0,0],mode="lines",line=dict(width=2+10*w,color=color),
                        hoverinfo="skip")
        fig.add_scatter(x=[x],y=[0],mode="markers+text",marker=dict(size=30,color=color),
                        text=[f"{label} = {value}"],textposition="top center",hoverinfo="skip")
    fig.add_scatter(x=[distance],y=[0],mode="markers+text",marker=dict(size=22,color="#8753ae",symbol="diamond"),
                    text=[f"{estimate:.2f}"],textposition="bottom center",hoverinfo="skip")
    fig.update_xaxes(range=[-6,46],tickvals=[0,10,20,30,40],ticksuffix=" m",fixedrange=True,showgrid=False)
    fig.update_yaxes(range=[-1,1],visible=False,fixedrange=True)
    fig.update_layout(height=155,margin=dict(t=6,b=25,l=6,r=6),showlegend=False)
    return fig,weights,estimate
