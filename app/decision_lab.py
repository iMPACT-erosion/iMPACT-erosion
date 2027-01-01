"""Decision metrics for paired Explore 8 and 9 orchard scenarios."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st

from iMPACTools import robust_decisions as rd, robust_processes as multi
from seasonal_lab import restore
from ui import ROOT


def load_pair(tmp, investments, seasonal):
    # Resolve classroom prices against the exact saved maps, even if a newer
    # export with the same filename exists on disk.
    if not investments and not seasonal:
        return rd.load(ROOT, None)
    root = Path(tmp)
    tmp = root/"iMPACT-Explore"/"results"
    tmp.mkdir(parents=True)
    folder = restore(investments, tmp)
    if seasonal:
        with ZipFile(BytesIO(seasonal)) as z:
            z.extractall(tmp)
        folder = Path(tmp)/"Montefrio_Seasonal_streamlit"
    return rd.load(root, folder)


@st.cache_data(max_entries=4, show_spinner="Checking paired scenarios, areas and annual costs…")
def inputs(investments, seasonal):
    with TemporaryDirectory() as tmp:
        data = load_pair(tmp, investments, seasonal)
        data.spatial = data.folder = None
        return data


@st.cache_data(max_entries=2, show_spinner="Routing the same scenarios for four plans and 16 formulations…")
def ensemble(investments, seasonal):
    with TemporaryDirectory() as tmp:
        data = load_pair(tmp, investments, seasonal)
        result = multi.prepare(ROOT, data)
        data.spatial = data.folder = None
        return result


def assess(data, budget, target, premium, severe, rule):
    strips = data.strip*(1+premium/100)
    prices = pd.Series([0., data.cover, strips, data.cover+strips], index=rd.PLANS)
    cost = prices*data.plans.ha
    allowed = cost.index[cost<=budget+1e-8]
    losses = data.losses[allowed]
    if severe:
        losses = losses.loc[losses.Untreated>=losses.Untreated.quantile(.75)]
    limit = losses.Untreated*(1-target/100)
    regret = losses.sub(losses.min(axis=1),axis=0)
    gap = losses.sub(limit,axis=0)
    report = pd.DataFrame({"€/yr": cost.loc[allowed], "Mean loss": losses.mean(),
                           "Worst loss": losses.max(), "Target met (%)": 100*(gap<=1e-8).mean(),
                           "Max shortfall": gap.clip(lower=0).max(), "Max regret": regret.max()})
    assert np.allclose(regret.min(axis=1),0)
    assert np.allclose(regret.add(losses.min(axis=1),axis=0),losses)
    assert (report["€/yr"]<=budget+1e-8).all()
    return SimpleNamespace(cost=cost, losses=losses, report=report, regret=regret,
                           leaders=rd.leaders(report,rule),limit=limit)


def stress(data, settings, chosen):
    rows = []
    for severe in (False,True):
        for premium in (-25,0,25):
            run = assess(data, **dict(settings,severe=severe,premium=premium))
            rows.append(dict(draws=len(run.losses),high_loss_only=severe,strip_change_pct=premium,
                             affordable=len(run.report),leaders=" / ".join(run.leaders),
                             chosen_cost=run.cost[chosen],chosen_feasible=chosen in run.report.index,
                             chosen_leads=chosen in run.leaders))
    return pd.DataFrame(rows)


def information(data, losses):
    fixed = losses.mean().min()
    perfect = losses.min(axis=1).mean()
    bound = max(0.,fixed-perfect)
    rows = []
    for name,x in data.inputs.loc[losses.index].items():
        groups = losses.groupby(x>x.median())
        means = groups.mean()
        informed = (means.min(axis=1)*groups.size()).sum()/len(losses)
        best = means.idxmin(axis=1)
        rows.append(dict(input=name, lower=best.get(False,"–"), upper=best.get(True,"–"),
                         potential_t_yr=max(0.,fixed-informed)))
    table = pd.DataFrame(rows).sort_values("potential_t_yr",ascending=False)
    assert table.potential_t_yr.max()<=bound+1e-7
    return bound,table


def package(data, settings, run, chosen, checks, monitor, advice, process):
    buf = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/"Montefrio_Decision_streamlit"
        folder.mkdir()
        record = dict(source=data.source,origin=data.origin,prices=data.note,cover_price=data.cover,
                      strip_price=data.strip,draws=len(run.losses),leaders=" / ".join(run.leaders),
                      chosen=chosen,seed=data.seed,**settings)
        pd.DataFrame([record]).to_csv(folder/"decision.csv",index=False)
        data.plans.assign(annual_eur=run.cost,affordable=run.cost<=settings["budget"]+1e-8).to_csv(folder/"plans.csv")
        run.report.to_csv(folder/"comparison.csv")
        run.losses.to_csv(folder/"losses.csv")
        run.regret.to_csv(folder/"regret.csv")
        data.inputs.loc[run.losses.index].to_csv(folder/"inputs.csv")
        checks.to_csv(folder/"stress.csv",index=False)
        monitor.to_csv(folder/"monitoring.csv",index=False)
        if process:
            multi.save(folder,process)
        (folder/"advice.txt").write_text(advice,encoding="utf-8")
        with ZipFile(buf,"w",ZIP_DEFLATED) as z:
            for path in folder.rglob("*"):
                if path.is_file():
                    z.write(path,path.relative_to(tmp))
    return buf.getvalue()
