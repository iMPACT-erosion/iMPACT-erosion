"""Cross a fixed Explore 6 footprint with two climates and two land calendars."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import pickle
import numpy as np
import pandas as pd
import streamlit as st

import orchard_transition as orchard
from iMPACTools import combined_impacts as ci, combined_processes as processes
from ui import ROOT


def supplied():
    base, m = orchard.supplied()
    mask, _ = orchard.lt.allocate(base, "Highest loss", 20, 50, 50)
    return base, mask, orchard.transition("Extra cover", 3, 4, 75, m), "Highest-loss 20% · March–June · 75% extra cover"


def run(base, mask, m, climate, land, shift, threshold):
    rain = m.R0 + climate / 100 * (np.roll(m.R1.to_numpy(), shift) - m.R0)
    cover = m.C + land / 100 * (m.C_new - m.C)
    months = m.assign(R_trial=rain, C_trial=cover, overlap=(rain-m.R0)*(cover-m.C))
    b, f, l, j = orchard.crossed(base, mask, m.assign(R1=rain, C_new=cover))
    maps = dict(Baseline=b, Climate=f, Land=l, Combined=j, Interaction=(j-f)-(l-b))
    report = ci.totals(base, maps, threshold)
    B, F, L, J = report["t/yr"]
    interaction = J-F-L+B
    mass = b[mask].sum()*base.ha
    months["interaction_t_yr"] = mass * months.overlap / (m.R0 @ m.C)
    assert np.isclose(months.interaction_t_yr.sum(), interaction)
    assert np.isclose(np.nansum(maps["Interaction"])*base.ha, interaction)
    assert np.allclose(maps["Interaction"][base.valid & ~mask], 0)
    codes = ci.hotspots(base, maps, threshold)
    areas = pd.DataFrame({name: [((codes == k) & zone).sum()*base.ha for k in range(4)]
                          for name, zone in [("Selected ha", mask), ("Outside ha", base.valid & ~mask)]},
                         index=["Neither", "Baseline only", "New", "Both"])
    assert np.isclose(areas.to_numpy().sum(), base.valid.sum()*base.ha)
    # The response is affine in the share of the climate change applied.
    end = orchard.crossed(base, mask, m.assign(R1=np.roll(m.R1.to_numpy(), shift), C_new=cover))[3]
    last = np.nansum(end)*base.ha
    assert np.isclose(J, L + climate/100*(last-L))
    return SimpleNamespace(maps=maps, months=months, report=report, interaction=interaction,
                           first=L, last=last, codes=codes, areas=areas)


@st.cache_data(hash_funcs={SimpleNamespace: pickle.dumps}, max_entries=2, show_spinner="Routing sediment for eight water formulations on shared hillslopes…")
def prepare(base, mask, calendar, plan):
    data = processes.prepare(ROOT, None, base, mask, calendar, plan, "Original", None)
    ledger = data.ledger
    assert np.allclose(ledger.gross, ledger.deposition + ledger.channel_storage + ledger.yield_t_yr)
    return data


def evaluate(data, before, after):
    result = processes.compute(data, before, after)
    scores = result.summary.loc[processes.NAMES]
    benefits = {}
    for key in ["positive_net_t_yr", "hotspot_ha", "outlet_t_yr"]:
        values = scores[key].unstack().reindex(processes.NAMES)
        benefits[key] = values.Climate - values.Combined
    frame = pd.DataFrame(benefits)
    assert np.allclose(frame.outlet_t_yr.iloc[::2], frame.outlet_t_yr.iloc[1::2])
    return result, frame


def archive(base, mask, plan, trial, label, extra):
    buffer = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "Montefrio_Combined_streamlit"
        ci.save(folder, base, mask, plan, trial.maps, trial.months, trial.report, label)
        if extra:
            processes.save(folder, *extra)
        with ZipFile(buffer, "w", ZIP_DEFLATED) as z:
            for path in folder.rglob("*"):
                if path.is_file():
                    z.write(path, path.relative_to(tmp))
    return buffer.getvalue()
