"""Western fits and notebook-compatible frozen sets for Test 9."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import streamlit as st

from ui import ROOT
from iMPACTools import calibration, equifinality as eq, process_calibration as field
from iMPACTools.catchment_maps import load_rusle_maps
from iMPACTools.joint_monte_carlo import load


@st.cache_resource(max_entries=3, show_spinner="Preparing the eight water formulations…")
def inputs(site, folder):
    path = ROOT/"Case_studies"/site
    maps = load_rusle_maps(path)
    ensemble = load(ROOT,site,maps,folder)
    points = calibration.sample_points(path,maps,calibration.SYNTHETIC)
    points["target"] = calibration.practice_loss(700*points.K*points.LS,seed=42)
    data = eq.prepare(ensemble,points,calibration.SYNTHETIC)
    x = data.selected[:,data.west]
    y = data.points.loc[data.west,"target"].to_numpy()
    c = np.clip((x@y)/(x*x).sum(axis=1),0,1)
    table = eq.summary(data,dict(zip(eq.MODELS,c)),.20)
    return maps,ensemble,data,table


@st.cache_resource(max_entries=2, show_spinner="Routing the water maps and fitting western cores…")
def fit(site, folder, tracer, sign):
    maps,ensemble,_,_ = inputs(site,folder)
    data = field.prepare(ROOT,ensemble,maps,tracer,sign)
    grid,best = field.fit(data)
    return data,grid,best


@st.cache_data(max_entries=4, show_spinner="Trying two lower capacity limits…")
def challenge(site,folder,tracer,sign):
    return field.check_bounds(*fit(site,folder,tracer,sign))


def manual(data,model,c,tc,k):
    route = np.flatnonzero((data.cover==c)&(data.capacity==tc))[0]
    m,t = divmod(field.MODELS.index(model),2)
    west = data.points.loc[data.points.fit].reset_index(drop=True).copy()
    west["Water"] = data.water[m,route,data.west].astype(float)
    west["Tillage"] = k*data.ctx.basis[t,data.west]
    west["Trial"] = west.Water + west.Tillage
    return west,float(data.outlet[m,route])


def rmse(frame, column):
    return float(np.sqrt(np.mean((frame[column]-frame.target)**2)))


def contrast(data,pool,column):
    ids = pool[column].idxmin(),pool[column].idxmax()
    extremes = pool.loc[list(dict.fromkeys(ids))]
    def predict(i):
        row = pool.loc[i]
        return field.rates(data,row.model,int(row.route),row.k)
    delta = predict(ids[1])-predict(ids[0])
    return extremes,field.proc.grid(data.ctx.data,delta)


def archive(site, practice, real, allowance):
    buf = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(buf,"w",ZIP_DEFLATED) as z:
        eq.save(Path(tmp)/f"{site}_EnsembleCalibration_streamlit",*practice,.20,allowance)
        if real is not None:
            field.save(Path(tmp)/f"{site}_ProcessCalibration_streamlit",*real,allowance)
        for f in Path(tmp).rglob("*"):
            if f.is_file():
                z.write(f,f.relative_to(tmp))
    return buf.getvalue()
