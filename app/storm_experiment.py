"""Explore 3 · paired ten-minute storms and monthly conservation checks."""
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import gzip

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT
from iMPACTools import rainfall_scenarios as rs, rainfall_bias as bias


@st.cache_resource(show_spinner="Reading ten-minute rainfall and separating storms…")
def inputs():
    return rs.inputs(ROOT)


@st.cache_resource(max_entries=5,show_spinner="Checking the water balance month by month…")
def simulate(within,between):
    rain,events,depths = inputs()
    table,series = rs.evaluate(events,depths,bias.redistribute,within,between)
    paired = rs.paired_series(rain,table,series)
    monthly = paired.groupby(paired.index.to_period("M")).sum()
    monthly.columns = ["mm","mm_new"]
    if not np.allclose(monthly.mm,monthly.mm_new,atol=1e-8,rtol=0):
        raise ValueError("The monthly rainfall totals do not match.")
    if not np.array_equal(paired.reference_mm>0,paired.scenario_mm>0):
        raise ValueError("The timing of the wet intervals changed.")
    annual = monthly.groupby(monthly.index.year).sum().rename_axis("year")
    for suffix in ("","_new"):
        depth = monthly["mm"+suffix]
        annual["MFI"+suffix] = depth.pow(2).groupby(depth.index.year).sum()/annual["mm"+suffix]
        annual["R"+suffix] = table.groupby(table.start.dt.year)["EI30"+suffix].sum().reindex(annual.index,fill_value=0)
    annual["delta_R"] = annual.R_new-annual.R
    return SimpleNamespace(table=table,series=series,pair=paired,monthly=monthly,annual=annual,
                           within=within,between=between,factor=annual.R_new.mean()/annual.R.mean())


def bars(x,ref,trial,units,axis,labels=("Reference","Scenario"),peak=None):
    fig = go.Figure()
    for name,y,col in zip(labels,(ref,trial),("#2988a6","#dc8031")):
        fig.add_bar(x=x,y=y,name=name,marker_color=col,
                    hovertemplate="%{x} · %{y:.2f} "+units+"<extra>"+name+"</extra>")
    if peak is not None:
        fig.add_vrect(x0=peak-.5,x1=peak+2.5,fillcolor="#8296ad",opacity=.18,line_width=0,layer="below")
    fig.update_layout(height=280,margin=dict(t=6,b=6,l=6,r=6),legend_orientation="h",
                      barmode="group",xaxis_title=axis,yaxis_title=units)
    return fig


def record(run,base):
    return dict(within=run.within,between=run.between,**base,R_ratio=run.factor,
                applied_R=base["R"]*run.factor,scenario_t_yr=base["baseline_t_yr"]*run.factor)


def archive(run,settings):
    buf = BytesIO()
    prefix = "Montefrio_Rain_streamlit/"
    with ZipFile(buf,"w",ZIP_DEFLATED) as z:
        summary = pd.DataFrame([dict(record=rs.FILE,minutes=rs.STEP,**settings)])
        z.writestr(prefix+"summary.csv",summary.to_csv(index=False))
        z.writestr(prefix+"storms.csv",run.table.to_csv(index=False))
        z.writestr(prefix+"annual.csv",run.annual.to_csv())
        z.writestr(prefix+"monthly.csv",run.monthly.to_csv())
        csv = run.pair.to_csv(index_label="datetime").encode("utf-8")
        z.writestr(prefix+"rain.csv.gz",gzip.compress(csv,compresslevel=3))
    return buf.getvalue()
