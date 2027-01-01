"""Test 10 · replay Test 9 fits, then score held-out predictions on request."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st

from ui import ROOT
import calibration_experiment as training
from iMPACTools import calibration, ensemble_validation as practice, process_validation as field
from iMPACTools.catchment_maps import load_rusle_maps


@st.cache_resource(max_entries=5,show_spinner="Checking the western fits and reserved locations…")
def load(site,tracer,sign,payload):
    # Read only the named CSV files produced by the Test 9 session, never extract arbitrary paths.
    with TemporaryDirectory() as tmp:
        path = None
        if payload:
            kind = "ProcessCalibration" if tracer else "EnsembleCalibration"
            path = Path(tmp)/f"{site}_{kind}_streamlit"
            path.mkdir()
            files = ["settings.csv","points.csv"] + (["fits.csv","candidates.csv"] if tracer else ["models.csv"])
            with ZipFile(BytesIO(payload)) as z:
                for name in files:
                    (path/name).write_bytes(z.read(f"{path.name}/{name}"))
        folder = ROOT/"Case_studies"/site
        if tracer and not path:
            # Use Test 9's actual split, including its tracer-specific boundary.
            return field.replay(*training.fit(site,None,tracer,sign),5,"Rebuilt Test 9")
        maps = load_rusle_maps(folder)
        if tracer:
            return field.load(ROOT,site,maps,(path,tracer,sign))
        points = calibration.sample_points(folder,maps,calibration.SYNTHETIC)
        points["target"] = calibration.practice_loss(700*points.K*points.LS,seed=42)
        return practice.load(ROOT,site,maps,points,calibration.SYNTHETIC,path)


def forecast(data,real,level):
    if real:
        frozen = field.freeze(data,level)
        return frozen,frozen.forecast
    frozen = practice.freeze(data,data.meta["allowance_pct"],seed=42,repeats=3000)
    east = data.sample.loc[~data.west,["ID","row","col"]].reset_index(drop=True)
    records = []
    for group in frozen.members:
        intervals = practice.intervals(frozen,group,level)
        records.append(east.join(intervals).assign(forecast=group))
    return frozen,pd.concat(records,ignore_index=True).rename(columns={
        "model_min":"solution_low","model_max":"solution_high"})


def evaluate(frozen,real,level):
    if real:
        return field.evaluate(frozen)
    table,detail = practice.evaluate(frozen,level)
    table = table.rename(columns={"RMSE":"east_RMSE","mean_width":"width","hits":"covered"})
    d = frozen.data
    west_pred = d.x[:,d.west]*d.table.C_fit.to_numpy()[:,None]
    target = d.sample.loc[d.west,"target"].to_numpy()
    for name,members in frozen.members.items():
        table.loc[name,"west_RMSE"] = np.sqrt(np.mean((west_pred[members].mean(axis=0)-target)**2))
    table["east_minus_west"] = table.east_RMSE-table.west_RMSE
    return SimpleNamespace(frozen=frozen,table=table,detail=detail.rename(columns={
        "model":"forecast","model_min":"solution_low","model_max":"solution_high"}),
        folds=practice.spatial_folds(d,frozen.allowance))


def archive(result,real,level,record):
    buf = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(buf,"w",ZIP_DEFLATED) as z:
        dest = Path(tmp)/"validation"
        if real:
            field.save(dest,result)
        else:
            practice.save(dest,result.frozen,level,result.folds)
        pd.DataFrame([record]).to_csv(dest/"decision.csv",index=False)
        for f in dest.glob("*.csv"):
            z.write(f,f.name)
    return buf.getvalue()
