"""Shared draws, teaching maps and notebook exports for Test 7."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st

from ui import ROOT
from iMPACTools import joint_monte_carlo as joint, process_monte_carlo as process
from iMPACTools.catchment_maps import load_rusle_maps
from iMPACTools.rusle_viewer import _layer


@st.cache_resource(max_entries=2, show_spinner="Building the eight water maps and two tillage laws…")
def context(site, folder):
    maps = load_rusle_maps(ROOT / "Case_studies" / site)
    return process.prepare(ROOT, joint.load(ROOT, site, maps, folder))


@st.cache_resource(max_entries=2, show_spinner="Routing the shared draws through the hillslopes…")
def water(site, folder, n, seed, water_pct):
    # Tillage is added after routing. Keep the cached arrays read-only across sessions.
    ctx = context(site, folder)
    draws = process.sample_inputs(ctx, n, seed, water_pct)
    values, outlet = process.route_draws(ctx, draws.ratio.to_numpy(), draws.TC0.to_numpy())
    values.flags.writeable = outlet.flags.writeable = False
    return values, outlet


def simulation(site, folder, settings):
    ctx = context(site, folder)
    values, outlet = water(site, folder, settings["n"], settings["seed"], settings["water_pct"])
    return SimpleNamespace(water=values, outlet=outlet, settings=settings,
                           draws=process.sample_inputs(ctx, **settings))


@st.cache_data(max_entries=6, show_spinner=False)
def risks(site, folder, settings, threshold):
    return process.maps(context(site, folder), simulation(site, folder, settings), threshold)


def inspect(ctx, sim, risk, idx, label, limit):
    local = process.at_cell(ctx, sim, idx)
    rows = []
    for name, y in local.items():
        rows.append([name, *np.percentile(y, [5,50,95]), 100*(y<0).mean(),
                     100*(y>limit).mean(), *joint.variance_parts(y)])
    summary = pd.DataFrame(rows, columns=["Process","P05","Median","P95","Gain %","Above %",
                                         "Structure","Parameters","Interaction"]).set_index("Process")
    row,col = np.unravel_index(np.flatnonzero(ctx.data.mask)[idx], ctx.data.mask.shape)
    record = dict(sim.settings, threshold=limit, location=label, row=int(row), col=int(col), storage_pct=25)
    return dict(local=local, summary=summary, sim=sim, risk=risk, record=record)


def payload(ctx, values, idx, units, dots):
    arr = process.grid(ctx.data, values)
    data = _layer(arr, "viridis", units, 0, 100, 1)
    ids = np.flatnonzero(ctx.data.mask)
    y,x = np.unravel_index(ids[dots], arr.shape)
    data.update(width=arr.shape[1], height=arr.shape[0], cell=int(ids[idx]),
                x=x.tolist(), y=y.tolist(), values={str(i):f"{v:.1f}" for i,v in zip(ids,values)})
    return data


def archive(ctx, gross, state):
    buf = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(buf, "w", ZIP_DEFLATED) as z:
        prefix = ctx.data.meta["site"]
        joint.save(Path(tmp)/f"{prefix}_JointMC_streamlit", ctx.data, gross)
        process.save(Path(tmp)/f"{prefix}_ProcessMC_streamlit", ctx, state)
        for f in Path(tmp).rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(tmp))
    return buf.getvalue()
