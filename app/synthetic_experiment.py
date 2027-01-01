"""Controlled landscapes for the first Explore lesson."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from catchment_experiment import map_data
from iMPACTools import synthetic_catchment as sc
from iMPACTools.rusle_viewer import _layer


@st.cache_data(max_entries=6,show_spinner="Filling depressions and tracing the main branch…")
def valley(seed,relief,roughness):
    model = sc.build(seed,relief,roughness)
    model.cell_ha = model.dx**2/10000
    model.areas = model.flow.d8.flat[model.path]*model.cell_ha
    payload = map_data(model)
    payload["mainPath"] = model.path.tolist()
    return model,payload


def surface(m):
    # Display the filled surface used by the flow model in local metric coordinates.
    x = np.arange(m.raw.shape[1])*m.dx
    y = np.arange(m.raw.shape[0])*m.dx
    fig = go.Figure(go.Surface(x=x,y=y,z=m.flow.z,showscale=False,
        colorscale=[[0,"#276c70"],[.22,"#68a786"],[.48,"#c0c77c"],[.72,"#c38d51"],[1,"#f8ebd3"]],
        hovertemplate="Elevation %{z:.1f} m<extra></extra>"))
    fig.add_scatter3d(x=x[m.c],y=y[m.r],z=m.flow.z.flat[m.path]+1,mode="lines",
                      line=dict(color="#164898",width=6),hoverinfo="skip")
    fig.update_layout(height=360,showlegend=False,margin=dict(l=0,r=0,t=0,b=0),
        scene=dict(xaxis_visible=False,yaxis=dict(visible=False,autorange="reversed"),
                   zaxis_visible=False,aspectmode="manual",aspectratio=dict(x=1,y=1,z=.003*m.relief),
                   camera=dict(eye=dict(x=1.15,y=-1.25,z=1.05))))
    return fig


def profile(m,i):
    fig = go.Figure()
    for name,v,axis,color in [("Area",m.areas,"y","#159681"),
                              ("Elevation",m.flow.z.flat[m.path],"y2","#d78534")]:
        fig.add_scatter(x=m.distance,y=v,name=name,mode="lines",yaxis=axis,line=dict(color=color),
                        hovertemplate=name+" %{y:.2f}<extra></extra>")
        fig.add_scatter(x=[m.distance[i]],y=[v[i]],mode="markers",yaxis=axis,showlegend=False,
                        marker=dict(color=color,size=10),hoverinfo="skip")
    fig.add_vline(x=m.distance[i],line_dash="dot",line_color="#999")
    fig.update_layout(height=295,legend_orientation="h",margin=dict(t=8,l=4,b=4,r=4),
        xaxis_title="Distance upstream (m)",yaxis_title="Area (ha)",
        yaxis2=dict(overlaying="y",side="right",title="Elevation (m)",showgrid=False))
    return fig


@st.cache_data(max_entries=8,show_spinner=False)
def compare(seed,relief,roughness,i,cutoff):
    m,_ = valley(seed,relief,roughness)
    v = sc.select(m,100*i/(len(m.path)-1))
    base,steep = sc.relief_test(v,cutoff)
    if v.mask.sum()!=m.flow.d8.flat[m.path[i]] or not np.array_equal(np.isfinite(base),np.isfinite(steep)):
        raise ValueError("Check the outlet area and paired hillslope cells.")
    return base,steep


def inspection(layer,cell,limit):
    p = _layer(layer,"YlOrRd","LS",0,limit,2)
    return dict(p,width=layer.shape[1],height=layer.shape[0],x=[],y=[],cell=int(cell),
                values={str(i):f"{layer.flat[i]:.3f}" for i in np.flatnonzero(np.isfinite(layer))})


def scenario(view,base,steep,c):
    factor = 700*.03
    rates = {"Original":factor*.2*base,"Double relief":factor*.2*steep,"New cover":factor*c*steep}
    summary = pd.DataFrame([dict(scenario=name,C=c if name=="New cover" else .2,
                                R=700,K=.03,P=1,mean_t_ha_yr=np.nanmean(v),
                                gross_t_yr=np.nansum(v)*view.model.cell_ha)
                            for name,v in rates.items()])
    required = .2*np.nanmean(base)/np.nanmean(steep)
    return SimpleNamespace(rates=rates,summary=summary,required=required)


def archive(view,cutoff,base,steep,run):
    buf = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(buf,"w",ZIP_DEFLATED) as z:
        dest = Path(tmp)/"Synthetic_catchment"
        sc.save_landscape(dest,view,cutoff,base,steep)
        run.summary.to_csv(dest/"scenarios.csv",index=False)
        for f in dest.iterdir():
            z.write(f,f.relative_to(tmp))
    return buf.getvalue()
