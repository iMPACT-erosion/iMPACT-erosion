"""Test 8 · SAFE PAWN analysis of paired Test 7 draws."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st
from safepython import PAWN

import monte_carlo_experiment as mc
from iMPACTools import ensemble_pawn as area, process_pawn as cell

_LOCK = RLock()


def snapshot(ctx, cfg, sim, result):
    """Keep the original design and responses, without retaining full raster stacks."""
    data = ctx.data
    meta = {**data.meta, **cfg}
    for key,(lo,hi) in zip(area.INPUTS,sim.bounds):
        meta[key+"_low"],meta[key+"_high"] = lo,hi
    gross = SimpleNamespace(meta=meta, table=data.table[area.EQUATIONS+["R","mean_t_ha_yr"]].copy(),
                            x=sim.draws[area.INPUTS].to_numpy(float), y=sim.y.copy())
    local = SimpleNamespace(meta={**data.meta, **result["record"]}, table=data.table.copy(),
                            x=result["sim"].draws[cell.INPUTS].copy(),
                            y=result["local"]["Combined"].copy(), outlet=result["sim"].outlet.copy())
    return gross,local


@st.cache_data(max_entries=2,show_spinner="Preparing an example from Test 7…")
def example(site):
    ctx = mc.context(site,None)
    cfg = dict(n=2000,seed=42,distribution="Uniform",threshold=70,model="M1")
    sim = mc.joint.simulate(ctx.data,**cfg)
    settings = dict(n=128,seed=42,passes=2,water_pct=100,tillage_pct=100)
    run = mc.simulation(site,None,settings)
    label = "Pu · ID M1-4" if site=="Montefrio" else "Pu · ID FD-22"
    idx = dict(ctx.points)[label]
    return snapshot(ctx,cfg,sim,mc.inspect(ctx,run,{},idx,label,20))


def scores(x,y,bins,repeats,seed,factor_labels):
    # SAFE uses NumPy's legacy RNG. Serialize calls and restore its previous state.
    with _LOCK:
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            median,_,_,dummy = PAWN.pawn_indices(x,y,bins,Nboot=repeats,dummy=True)
        finally:
            np.random.set_state(state)
    bounds = np.percentile(np.column_stack([median,dummy]),[5,50,95],axis=0).T
    return pd.DataFrame(bounds,index=factor_labels+["Dummy"],columns=["p05","PAWN","p95"])


@st.cache_data(max_entries=8,show_spinner="Running SAFE on eight paired orchard models…")
def gross_run(meta, table, x, y, n, groups, threshold, shrink, repeats):
    data = SimpleNamespace(meta=meta, table=table, x=x, y=y)
    return area.compare(data,scores,n,groups,threshold,shrink,repeats)


@st.cache_data(max_entries=8,show_spinner="Checking the 16 combinations at the selected cell and outlet…")
def local_run(meta, table, x, y, outlet, groups, threshold, repeats):
    data = SimpleNamespace(meta=meta, table=table, x=x, y=y, outlet=outlet)
    return cell.compare(data,scores,groups,threshold,repeats)


def archive(gross,local):
    buf = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(buf,"w",ZIP_DEFLATED) as z:
        prefix = gross.settings["site"]
        area.save(Path(tmp)/f"{prefix}_EnsemblePAWN_streamlit",gross)
        cell.save(Path(tmp)/f"{prefix}_ProcessPAWN_streamlit",local)
        for f in Path(tmp).rglob("*.csv"):
            z.write(f,f.relative_to(tmp))
    return buf.getvalue()
