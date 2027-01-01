"""Annual orchard budgets, measured in whole cells, for Explore 8."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import pickle

import numpy as np
import pandas as pd
import streamlit as st

import crossed_scenarios as crossed
from iMPACTools import mitigation as mit, mitigation_ensemble as multi
from ui import ROOT


def inputs(saved):
    if saved:
        base, rain, combined, m = (saved[k] for k in ("base", "climate", "combined", "months"))
        label = "Explore 7 · " + saved["label"]
    else:
        base, mask, months, _ = crossed.supplied()
        run = crossed.run(base, mask, months, 100, 100, 0, 100)
        rain, combined, m = run.maps["Climate"], run.maps["Combined"], run.months
        label = "Supplied Explore 7 example"
    return SimpleNamespace(A=rain, baseline=base.A, combined=combined, valid=base.valid,
                           P=base.P, grid=base.grid, ha=base.ha, source=label, site=base.site), (
                           m[["R0", "R_trial", "C", "C_trial"]].copy())


def compare(base, m, budget, place, cover_cost, strip_cost, start, ground, target_p):
    active = (np.arange(1,13)-start) % 12 < 4
    calendar = m.assign(C_cover=m.C * np.where(active, 1-.9*ground/100, 1.))
    cover = (m.R_trial @ calendar.C_cover) / (m.R_trial @ m.C)
    strip = min(base.P, target_p) / base.P
    cells, _ = mit.ranked_cells(base, place, 50, 50)
    area = np.arange(len(cells)+1)*base.ha
    mass = np.r_[0., np.cumsum(base.A.flat[cells]*base.ha)]
    historical = np.nansum(base.baseline)*base.ha
    total = np.nansum(base.A)*base.ha
    needed = max(0., total-historical)
    rows, curves, masks, rates = {}, {}, {}, {}
    for name, price, ratio in zip(mit.NAMES, (cover_cost, strip_cost, cover_cost+strip_cost),
                                  (cover, strip, cover*strip)):
        cost, avoided = area*price, mass*(1-ratio)
        curves[name] = cost, avoided
        n = np.searchsorted(cost, budget+1e-9, side="right")-1
        mask = np.zeros_like(base.valid)
        mask.flat[cells[:n]] = True
        masks[name] = mask
        rates[name] = np.where(mask, base.A*ratio, base.A)
        assert np.isclose(np.nansum(base.A-rates[name])*base.ha, avoided[n])
        assert cost[n] <= budget+1e-8 and np.isclose(cost[n], mask.sum()*base.ha*price)
        reach = np.flatnonzero(avoided >= needed-1e-8)
        recovery = cost[reach[0]] if reach.size else np.nan
        rows[name] = dict(unit_cost=price, ratio=ratio, cells=n, treated_ha=area[n],
                          spent=cost[n], unspent=max(0., budget-cost[n]), avoided=avoided[n],
                          euros_per_t=cost[n]/avoided[n] if avoided[n]>1e-8 else np.nan,
                          remaining=total-avoided[n], gap_t_yr=total-avoided[n]-historical,
                          recovery_eur_yr=recovery, within_budget=recovery<=budget+1e-8)
    return SimpleNamespace(table=pd.DataFrame.from_dict(rows, orient="index"), curves=curves,
                           calendar=calendar, masks=masks, rates=rates, needed=needed,
                           historical=historical, total=total, previous=np.nansum(base.combined)*base.ha)


def winner(values):
    high = values.max()
    return " / ".join(values.index[np.isclose(values, high, rtol=1e-9)]) if high>1e-8 else "No action"


def challenge(base, m, plan):
    rows = []
    for location in ("Highest loss", "Local patch"):
        for factor in (.75, 1., 1.25):
            price = plan["strip_cost"]*factor
            result = compare(base, m, **dict(plan, place=location, strip_cost=price))
            values = result.table.avoided
            rows.append([location, price, winner(values), values.max()])
    return pd.DataFrame(rows, columns=["Location", "Strip €/ha/yr", "Most tonnes avoided", "t/yr"])


@st.cache_data(max_entries=3, hash_funcs={SimpleNamespace: pickle.dumps},
               show_spinner="Routing the same three investments through 16 formulations…")
def ensemble(base, calendar, table, masks, passes):
    run = multi.evaluate(ROOT, base, calendar, table, masks, None, passes)
    frame = run[0]
    assert np.allclose(frame.Gross, frame.Deposition + frame.Storage + frame.Outlet)
    return run


def package(base, plan, run, tests, process):
    from iMPACTools import seasonal_sensitivity
    buf = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/"Montefrio_Mitigation_streamlit"
        mit.save(folder, base, run.calendar, plan, run.table, run.masks, run.rates)
        tests.to_csv(folder/"sensitivity.csv", index=False)
        if process:
            multi.save(folder, process)
        data = seasonal_sensitivity.load(ROOT, folder)
        data.folder = None
        with ZipFile(buf, "w", ZIP_DEFLATED) as z:
            for path in folder.rglob("*"):
                if path.is_file():
                    z.write(path, path.relative_to(tmp))
    return buf.getvalue(), data
