"""Explore 2 · use the notebook's reference checks, common cells and export format."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st

from ui import ROOT
from iMPACTools import scenario_baseline as baseline, calibrated_baseline as calibrated


def live_start(run):
    maps = run.maps
    valid = maps.valid.copy()
    k,ls = (np.where(valid,x,np.nan) for x in (maps.K,maps.LS))
    return SimpleNamespace(site=run.site,source="Start 10 session",origin="Start 10 · untreated",
                           metadata=run.record.copy(),grid=maps.grid,R=run.R,K=k,LS=ls,C=run.C,P=run.P,
                           ha=maps.cell_ha,valid=valid,A=run.R*k*ls*run.C*run.P)


@st.cache_data(max_entries=4,show_spinner=False)
def synthetic(view,cutoff,original,doubled):
    from iMPACTools.synthetic_catchment import save_landscape
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/"iMPACT-Explore"/"results"/"Synthetic_session"
        save_landscape(folder,view,cutoff,original,doubled)
        return baseline.load_reference(Path(tmp),folder)


@st.cache_data(max_entries=4,show_spinner="Checking the frozen western fit and its maps…")
def frozen(site,snapshot,practice):
    from validation_experiment import load
    from iMPACTools.joint_monte_carlo import load as ensemble_load
    base = baseline.load_reference(ROOT,ROOT/"Case_studies"/site)
    tracer,sign = (None,None) if practice else (snapshot["tracer"],snapshot["sign"])
    replay = load(site,tracer,sign,snapshot["payload"])
    maps = baseline.load_rusle_maps(ROOT/"Case_studies"/site)
    if practice:
        folder = ROOT/"iMPACT-Start"/"results"/snapshot["ensemble"]
        ensemble = ensemble_load(ROOT,site,maps,None if snapshot["ensemble"]=="Rebuilt Start 10" else folder)
        model = replay.table.RMSE_fit.idxmin()
        row = replay.table.loc[model]
        k,ls = calibrated.water_factors(ROOT,site,maps,ensemble,model)
        r,c,p = row.R,row.C_fit,replay.meta["P"]
        info = dict(model=model,calibration=replay.meta["calibration"],targets="Simulated practice",
                    west_RMSE=row.RMSE_fit,objective="Western gross RMSE",scenario=ensemble.meta["scenario"],
                    ensemble=snapshot["ensemble"],R_equation=row["R equation"],K_equation=row["K equation"],
                    S_equation=row["S equation"])
    else:
        best = replay.rows.loc[replay.rows.RMSE.idxmin()]
        r,k,ls,c,p,info = calibrated.western_source(ROOT,site,maps,replay,best)
    loss = r*k*ls*c*p
    if not 0<c<=1 or not np.nansum(loss)>0:
        raise ValueError("This western fit has zero gross loss. A percentage change needs a positive baseline.")
    info.update(quantity="Gross sheet and rill source",reference=base.source)
    return SimpleNamespace(site=site,source=info["calibration"],origin="Test 9 · "+info["model"],
                           metadata=info,grid=base.grid,ha=base.ha,valid=np.isfinite(loss),A=loss,
                           R=r,K=k,LS=ls,C=c,P=p)


@st.cache_data(max_entries=6,show_spinner="Checking the input maps…")
def from_disk(path,choice,version):
    base = baseline.load_reference(ROOT,path)
    return calibrated.apply(ROOT,base,choice)


def disk(path,choice=None):
    files = [p for p in (path,choice) if isinstance(p,Path)]
    version = tuple(f.stat().st_mtime_ns for p in files for f in sorted(p.rglob("*"))
                    if f.suffix.lower() in (".tif",".csv",".xlsx"))
    return from_disk(path,choice,version)


PATTERNS = ["Highest loss","Lowest loss","Random","Southern edge"]


def simulate(run,r_change,cut,missing,pattern):
    ids = np.flatnonzero(run.valid)
    if pattern=="Random":
        ordered = np.random.default_rng(42).permutation(ids)
    elif pattern=="Southern edge":
        ordered = ids[::-1]
    else:
        direction = -1 if pattern=="Highest loss" else 1
        ordered = ids[np.argsort(direction*run.A.flat[ids],kind="stable")]
    hidden = ordered[:round(len(ids)*missing/100)]
    multiplier = (1+r_change/100)*(1-cut/100)
    trial = run.A*multiplier
    trial.flat[hidden] = np.nan
    common = run.valid & np.isfinite(trial)
    table = baseline.paired(run.A,trial,run.ha)
    full,before,after = table.Total_t_yr
    omitted = run.A.flat[hidden].sum()*run.ha
    if not np.isclose(after-full,after-before-omitted) or not np.isclose(after,before*multiplier):
        raise ValueError("Paired totals do not reconcile.")
    return SimpleNamespace(trial=trial,common=common,table=table,full=full,before=before,after=after,
                           omitted=omitted,multiplier=multiplier)


def archive(run,trial,settings):
    buf = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(buf,"w",ZIP_DEFLATED) as z:
        dest = Path(tmp)/f"{run.site}_Baseline_streamlit"
        baseline.save(dest,run,trial,settings)
        for f in dest.iterdir():
            z.write(f,f.relative_to(tmp))
    return buf.getvalue()
