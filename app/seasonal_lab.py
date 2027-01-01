"""Paired seasonal gross losses and optional spatial sensitivity for Explore 9."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st

from iMPACTools import seasonal_sensitivity as ss, seasonal_processes as spatial, robust_decisions as rd
from ui import ROOT


def restore(payload, tmp):
    if payload is None:
        return None
    with ZipFile(BytesIO(payload)) as z:
        z.extractall(tmp)
    return Path(tmp)/"Montefrio_Mitigation_streamlit"


@st.cache_data(max_entries=4, show_spinner="Checking the treatment areas and calendars…")
def inputs(payload):
    with TemporaryDirectory() as tmp:
        folder = restore(payload, tmp)
        data = ss.load(ROOT, folder)
        prices = dict(cover_cost=200., strip_cost=400., budget=1200.)
        if folder:
            row = pd.read_csv(folder/"summary.csv").iloc[0]
            prices = {k:float(row[k]) for k in prices}
        return dict(total=data.total, months=data.months, strip=data.strip_ratio,
                    plans=data.summary, prices=prices, source=data.source)


def simulate(data, x):
    m = data["months"]
    rain = m.R_trial.to_numpy()*x[:,ss.SEASON]
    original = m.C.to_numpy()
    protected = original + x[:,5:6]*(m.C_cover.to_numpy()-original)
    strips = 1-x[:,6:7]*(1-data["strip"])
    scale = data["total"]*x[:,4:5]/(m.R_trial @ m.C)
    runs = {}
    for plan, share in data["plans"]["share"].items():
        inside = protected if plan in ("Cover","Both") else original
        if plan in ("Strips","Both"):
            inside = inside*strips
        monthly = scale*rain*((1-share)*original + share*inside)
        seasons = {period:monthly[:,ss.SEASON==i].sum(axis=1) for i,period in enumerate(ss.PERIODS[:4])}
        runs[plan] = pd.DataFrame(dict(**seasons, Annual=monthly.sum(axis=1)))
        assert np.allclose(runs[plan].iloc[:,:4].sum(axis=1), runs[plan].Annual)
    return runs


def sample(data, draws, seed, rain, soil, delivery, bins):
    widths = np.array([rain]*4+[soil])/100
    x = np.random.default_rng(seed).uniform(np.r_[1-widths,delivery/100,delivery/100],
                                          np.r_[1+widths,1.,1.], (draws,7))
    return x, simulate(data,x)


@st.cache_data(max_entries=5, show_spinner="Comparing seasons and investments with SAFE PAWN…")
def experiment(data, design):
    ones = np.ones((1,7))
    nominal = simulate(data, ones)
    assert np.allclose([v.Annual.iloc[0] for v in nominal.values()],data["plans"].nominal_t_yr)
    ones[:,5:] = 0
    assert all(np.isclose(v.Annual.iloc[0],data["total"]) for v in simulate(data,ones).values())
    x, runs = sample(data, **design)
    scores, avoided = {}, {}
    for plan, frame in runs.items():
        for period in ss.PERIODS:
            scores[plan,period] = ss.scores(x,frame[period].to_numpy(),design["seed"],bins=design["bins"])
        if plan != "Untreated":
            y = (runs["Untreated"].Annual-frame.Annual).to_numpy()
            assert y.min()>=-1e-8
            if np.allclose(y,0,atol=1e-8):
                y[:] = 0.
            avoided[plan] = ss.scores(x,y,design["seed"],bins=design["bins"])
    return SimpleNamespace(x=x,runs=runs, scores=pd.concat(scores,names=["plan","period","factor"]),
                           avoided=pd.concat(avoided,names=["plan","factor"]))


@st.cache_data(max_entries=8, show_spinner="Checking the ranking with three sample sizes and three seeds…")
def stability(data, design, plan):
    checks = []
    for draws in (400,1000,3000):
        for seed in (7,42,91):
            x,runs = sample(data, **dict(design,draws=draws,seed=seed))
            scores = ss.scores(x,runs[plan].Annual.to_numpy(),seed,bins=design["bins"]).PAWN
            ranked = scores.loc[ss.FACTORS].sort_values(ascending=False)
            checks.append(dict(draws=draws,seed=seed,first=ranked.index[0],second=ranked.index[1],
                               gap=ranked.iloc[0]-ranked.iloc[1],**scores.to_dict()))
    return pd.DataFrame(checks)


@st.cache_data(max_entries=2, show_spinner="Routing the paired draws and checking all 16 formulations…")
def downstream(payload, plan, x, seed, capacity, depth, bins):
    with TemporaryDirectory() as tmp:
        data = ss.load(ROOT,restore(payload,tmp))
        ctx = spatial.prepare(ROOT,data)
        result = spatial.analyse(ctx,plan,x,seed,capacity,depth,bins=bins)
        assert np.allclose(result.outputs["Remaining"][2,::2],result.outputs["Remaining"][2,1::2])
        return result


def package(data, design, plan, run, checks, process):
    buf = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/"Montefrio_Seasonal_streamlit"
        folder.mkdir()
        settings = dict(source=data["source"],strip_ratio=data["strip"],plan=plan,repeats=20,
                        **design,**data["prices"])
        pd.DataFrame([settings]).to_csv(folder/"settings.csv",index=False)
        data["plans"].to_csv(folder/"plans.csv",index_label="Plan")
        data["months"].to_csv(folder/"monthly.csv",index_label="month")
        pd.DataFrame(run.x,columns=ss.FACTORS).to_csv(folder/"inputs.csv",index_label="draw")
        pd.concat(run.runs,names=["plan","draw"]).to_csv(folder/"losses.csv")
        run.scores.to_csv(folder/"indices.csv")
        run.avoided.to_csv(folder/"avoided_indices.csv")
        checks.to_csv(folder/"stability.csv",index=False)
        if process:
            spatial.save(folder,process)
        decision = rd.load(ROOT,folder)
        decision.folder = None
        with ZipFile(buf,"w",ZIP_DEFLATED) as z:
            for path in folder.rglob("*"):
                if path.is_file():
                    z.write(path,path.relative_to(tmp))
    return buf.getvalue(),decision
