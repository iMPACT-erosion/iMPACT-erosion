"""Monthly RUSLE exposure and Explore 5 notebook export."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st

import bias_experiment
import storm_experiment
from iMPACTools import climate_loss as climate


@st.cache_data(show_spinner="Rebuilding the Explore 4 comparison for 2023–2024…")
def example():
    rain = storm_experiment.simulate(25, 15).pair
    return bias_experiment.climate_profiles(bias_experiment.calculate(rain, .75, .6))


def simulate(weather, shape, base, method, shift, fixed, threshold, scale=1.):
    hist = weather[method, "validation"]
    trial = np.roll(weather[method, "scenario"], shift)
    if min(hist.sum(), trial.sum(), base.C, base.R) <= 0:
        raise ValueError("This comparison needs positive annual erosivity and cover factors.")
    r0 = base.R * hist / hist.sum()
    r1 = base.R * trial / (trial.sum() if fixed else hist.sum())
    if not fixed:
        r1 *= scale
    c = shape * base.C / np.average(shape, weights=r0)
    if c.max() > 1:
        c = base.C + (c - base.C) * (1 - base.C) / (c.max() - base.C)
    months = pd.DataFrame(dict(R0=r0, R1=r1, C=c, RC0=r0*c, RC1=r1*c), index=climate.MONTHS)
    ratio = months.RC1.sum() / months.RC0.sum()
    if np.isclose(ratio, 1, atol=1e-12, rtol=0):
        ratio = 1.
    after = base.A * ratio
    mass = np.nansum(base.A) * base.ha
    annual = mass * r1.sum() / r0.sum()
    total = np.nansum(after) * base.ha
    months["delta_t_yr"] = mass * (months.RC1 - months.RC0) / months.RC0.sum()
    assert np.isclose(months.RC0.sum(), base.R * base.C)
    assert np.isclose(months.delta_t_yr.sum(), total - mass)
    stats = dict(method=method, shift=shift, fixed=fixed, threshold=threshold, scale=scale,
                 baseline_t_yr=mass, annual_only_t_yr=annual, timing_effect_t_yr=total-annual,
                 scenario_t_yr=total, change_pct=100*(ratio-1),
                 before_ha=(base.A > threshold).sum()*base.ha,
                 after_ha=(after > threshold).sum()*base.ha)
    return months, stats, after


def archive(base, trial, comparison, sources):
    months, stats, after = trial
    buf = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "Montefrio_Climate_streamlit"
        climate.save(folder, base, months, stats, after, comparison,
                     dict(**sources, scenario_R=months.R1.sum(),
                          scenario_C=months.RC1.sum()/months.R1.sum()))
        with ZipFile(buf, "w", ZIP_DEFLATED) as z:
            for path in folder.iterdir():
                z.write(path, path.relative_to(tmp))
    return buf.getvalue()
