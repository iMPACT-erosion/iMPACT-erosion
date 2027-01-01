"""Spatial and seasonal land transitions compatible with Explore 6 and 7."""
from copy import copy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from iMPACTools import land_transition as lt, land_comparison as paired
from seasonal_loss_experiment import example, simulate
from baseline_experiment import disk
from ui import ROOT

SITE = ROOT / "Case_studies" / "Montefrio"


def supplied():
    base = disk(SITE)
    months = simulate(example(), lt.climate.calendar(None), base, "Reference", 0, False, 25)[0]
    return base, months[["R0", "R1", "C"]].copy()


def transition(use, start, duration, ground, history):
    c = history.C.to_numpy().copy()
    if use == "Extra cover":
        active = (np.arange(1, 13) - start) % 12 < duration
        c[active] *= 1 - .9 * ground / 100
    elif use != "No change":
        c[:] = lt.PRESETS[use][0]
    return history.assign(C_new=c)


def evaluate(base, months, plan):
    mask, point = lt.allocate(base, *(plan[k] for k in ("place", "area", "east", "south")))
    table = transition(*(plan[k] for k in ("use", "start", "duration", "ground")), months)
    old = np.average(table.C, weights=table.R0)
    new = np.average(table.C_new, weights=table.R0)
    assert np.isclose(old, base.C)
    after = np.where(mask, base.A * (new / old), base.A)
    mass = np.nansum(base.A) * base.ha
    share = base.A[mask].sum() * base.ha / mass
    avoided = np.nansum(base.A - after) * base.ha
    assert np.isclose(avoided, mass * share * (1 - new / old))
    assert np.array_equal(after[~mask], base.A[~mask], equal_nan=True)
    stats = dict(treated_ha=mask.sum()*base.ha, share_pct=100*share, new_C=new,
                 baseline_t_yr=mass, scenario_t_yr=mass-avoided, avoided_t_yr=avoided,
                 reduction_pct=100*avoided/mass)
    return mask, point, table, after, stats


def windows(base, months):
    mask, _ = lt.allocate(base, "Highest loss", 20, 50, 50)
    share = base.A[mask].sum() / np.nansum(base.A)
    rows = []
    for start in range(1, 13):
        m = transition("Extra cover", start, 4, 100, months)
        maximum = 100 * share * (1 - (m.R0 @ m.C_new) / (m.R0 @ m.C))
        minimum = next((f"{g}%" for g in range(0, 101, 5) if maximum*g/100 >= 20), "Out of reach")
        rows.append((maximum, minimum))
    return pd.DataFrame(rows, index=lt.MONTHS, columns=["Maximum reduction (%)", "Minimum extra cover"])


def crossed(base, mask, m):
    denominator = m.R0 @ m.C
    climate = base.A * ((m.R1 @ m.C) / denominator)
    land = np.where(mask, base.A * ((m.R0 @ m.C_new) / denominator), base.A)
    combined = np.where(mask, base.A * ((m.R1 @ m.C_new) / denominator), climate)
    return base.A, climate, land, combined


def models(base, months, reference):
    ref, cal = (reference, base) if reference is not None else (base, disk(SITE, "Practice"))
    if any(ref.grid[k] != cal.grid[k] for k in ("crs", "transform", "width", "height")):
        raise ValueError("Both models need the same grid.")
    common = ref.valid & cal.valid
    views, calendars = [], []
    for model in (ref, cal):
        view = copy(model)
        view.valid = common
        view.A = np.where(common, model.A, np.nan)
        if not view.A[common].sum() > 0:
            raise ValueError("Both models need positive loss on shared land.")
        table = months.copy()
        table[["R0", "R1"]] *= model.R / base.R
        c = table.C * model.C / base.C
        if c.max() > 1:
            c = model.C + (c - model.C)*(1-model.C)/(c.max()-model.C)
        table["C"] = c
        assert np.isclose(table.R0 @ table.C, model.R*model.C)
        views.append(view)
        calendars.append(table)
    return SimpleNamespace(models=views, months=calendars, valid=common, ha=base.ha, metadata=cal.metadata)


def archive(base, plan, trial, comparison, pair, result):
    buf = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "Montefrio_Transition_streamlit"
        lt.save(folder, base, plan, trial, comparison)
        if pair is not None:
            paired.save(folder, pair, result)
        with ZipFile(buf, "w", ZIP_DEFLATED) as z:
            for path in folder.rglob("*"):
                if path.is_file():
                    z.write(path, path.relative_to(tmp))
    return buf.getvalue()
