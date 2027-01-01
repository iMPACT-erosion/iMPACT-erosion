"""Explore 4 · fit only on historical rain, then transfer both corrections."""
import gzip
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st

from iMPACTools import rainfall_bias as rb, climate_loss as cl


@st.cache_data(max_entries=4, show_spinner="Checking both records, storm by storm…")
def calculate(pair, exponent, smoothing):
    train = pair.reference_mm.loc[:"2022"]
    raw = rb.model(train, exponent, smoothing)
    fit = cl.fit_daily(rb.daily(train), rb.daily(raw))
    frames, scores, years = {}, {}, {}
    for key, col in zip(("validation", "scenario"), ("reference_mm", "scenario_mm")):
        frame = rb.correct(pair[col].loc["2023":], fit, cl.map_daily, exponent, smoothing)
        frames[key] = frame
        scores[key], years[key] = rb.diagnostics(frame)
    change = 100 * (scores["scenario"]["Mean R"] / scores["validation"]["Mean R"] - 1)
    return SimpleNamespace(fit=fit, frames=frames, scores=scores, years=years, change=change,
                           training=rb.daily(train).mean(), raw=rb.daily(raw).mean())


def climate_profiles(run):
    monthly = {}
    for key, frame in run.frames.items():
        for name in frame:
            events = rb.catalogue(frame[name], 10)
            values = events.groupby(events.start.dt.month).EI30.sum().reindex(range(1, 13), fill_value=0)
            monthly[name, key] = values.to_numpy() / len(run.years[key])
            assert np.isclose(monthly[name, key].sum(), run.scores[key].loc[name, "Mean R"])
    return monthly


def package(run, settings, method):
    buf = BytesIO()
    profiles = climate_profiles(run)
    monthly = {key: profiles[method, key] for key in run.frames}
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        def save(name, table, **kwargs):
            z.writestr("Montefrio_Bias_streamlit/" + name, table.to_csv(**kwargs))

        fit = run.fit
        save("summary.csv", pd.DataFrame([dict(**settings, mean_factor=fit["factor"],
             method=method, fit_years="2020-2022", test_years="2023-2024", minutes=10)]), index=False)
        save("mapping.csv", pd.DataFrame(dict(raw_mm=fit["x"], reference_mm=fit["y"])), index=False)
        save("scores.csv", pd.concat(run.scores, names=["experiment", "method"]))
        save("annual_R.csv", pd.concat(run.years, names=["experiment", "year"]))
        for key, frame in run.frames.items():
            csv = frame.to_csv(index_label="datetime").encode()
            z.writestr(f"Montefrio_Bias_streamlit/{key}.csv.gz", gzip.compress(csv, compresslevel=3))
    return dict(settings=settings, method=method, monthly=monthly, profiles=profiles, archive=buf.getvalue())
