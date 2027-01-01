"""Annual history experiments and notebook-compatible Test 5 outputs."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from iMPACTools import erosion_history as history, redistribution_history as evolution
from iMPACTools.catchment_maps import load_rusle_maps
from iMPACTools.rusle_viewer import _layer


def climate(folder):
    monthly,audit,rain = history.rainfall(folder)
    annual = audit.copy()
    annual["rain_mm"] = rain.sum(axis=1,min_count=12)
    mfi = rain.pow(2).sum(axis=1).div(annual.rain_mm.replace(0,np.nan))
    annual["MFI"] = mfi.fillna(0.).where(annual.complete)
    reference = annual.loc[annual.complete & (annual.coverage>=.90),"MFI"].mean()
    if not np.isfinite(reference) or reference<=0:
        raise ValueError("No reference rainfall period with sufficient coverage.")
    annual["R_proxy"] = 700*annual.MFI/reference
    return monthly,annual,reference


def cover(annual,maps,first,last,coverage,start,initial,after):
    table = annual.loc[annual.complete & (annual.coverage>=coverage/100)
                       & annual.index.to_series().between(first,last)].copy()
    table["C"] = np.where(table.index<start,initial,after)
    scale = np.nanmean(maps.K*maps.LS)
    table["baseline"] = scale*table.R_proxy*initial
    table["scenario"] = scale*table.R_proxy*table.C
    table["avoided"] = table.baseline-table.scenario
    table["cumulative"] = table.scenario.cumsum()
    return table


def schedule(series,before,after,change):
    counts = np.where(series.table.index<change,before,after)
    unit = np.where(series.network.active,series.per_pass,np.nan)
    water = series.water.mean(axis=0)
    till = counts.mean()*unit
    means = dict(water=water,tillage=till,combined=water+till)
    mass = series.audit.copy()
    mass["passes"] = counts
    mass["tillage_moved_full_DEM_t_yr"] = counts*np.nansum(np.maximum(series.per_pass,0))*series.network.ha
    return means,mass,unit


def local_series(series,mass,unit,rc,before):
    water = series.water[:,rc[0],rc[1]]
    local = pd.DataFrame(dict(passes=mass.passes,water=water,tillage=mass.passes*unit[rc]))
    local["combined"] = local.water+local.tillage
    local["unchanged_passes"] = water+before*unit[rc]
    local["cumulative"] = local.combined.cumsum()
    local["avoided_net_loss"] = local.unchanged_passes-local.combined
    return local


def averages(cores,means):
    pairs = cores.copy()
    for name,layer in means.items():
        pairs[name+"_mean"] = layer[pairs.row.to_numpy(),pairs.col.to_numpy()]
    return pairs


def chart(frame,columns,units,year,first,last,bars=False):
    fig = go.Figure()
    for (column,label),color in zip(columns.items(),["#397fb8","#de893e","#169477"]):
        values = frame[column].reindex(range(first,last+1))
        if bars:
            fig.add_bar(x=values.index,y=values,name=label,marker_color=color)
        else:
            fig.add_scatter(x=values.index,y=values,name=label,mode="lines+markers",
                            line=dict(color=color,width=2.5),connectgaps=False)
    fig.add_vline(x=year,line_dash="dot",line_color="#989898")
    fig.update_xaxes(tickformat="d",range=[first-.6,last+.6],dtick=max(1,(last-first)//6))
    return fig.update_layout(height=315,yaxis_title=units,hovermode="x unified",
                             margin=dict(t=8,l=4,b=10,r=4),legend=dict(orientation="h"))


def inspector(values,cell,points,units):
    bound = max(float(np.nanpercentile(abs(values),98)),1e-8)
    payload = _layer(values,"RdBu_r",units,-bound,bound,2)
    payload.update(width=values.shape[1],height=values.shape[0],cell=int(cell),
                   x=points.col.tolist(),y=points.row.tolist(),
                   values={str(i):f"{values.flat[i]:+.2f}" for i in np.flatnonzero(np.isfinite(values))})
    return payload


def archive(series,maps,monthly,annual,reference,settings,params,local,mass,means,pairs):
    table = series.table
    pattern = maps.K*maps.LS
    rates = table.R_proxy*table.C
    totals = {k:v*len(table) for k,v in means.items()}
    layers = {"Selected year":pattern*rates.loc[settings["selected_year"]],
              "Mean":pattern*rates.mean(),"Cumulative":pattern*rates.sum(),
              "Avoided":pattern*(table.R_proxy*params["initial_C"]-rates).sum()}
    result = dict(settings=settings,layers=layers,table=table)
    details = dict(params,fill_source="Supplied",R_reference=700.,MFI_reference=reference,P=1.,
                   area_ha=maps.area,reference_coverage_pct=90,tillage_k_per_pass=.225,
                   tillage_axes="Both axes",TC0_t_yr=series.capacity,channel_retention_pct=series.storage)
    name = f"{settings['site']}_History_Streamlit"
    buffer = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/name
        history.save_history(folder,result,monthly,annual,maps,details)
        evolution.save(folder,series,dict(means=means,sums=totals,local=local,mass=mass,pairs=pairs))
        with ZipFile(buffer,"w",ZIP_DEFLATED) as out:
            for path in folder.rglob("*"):
                if path.is_file():
                    out.write(path,path.relative_to(tmp))
    return name+".zip",buffer.getvalue()
