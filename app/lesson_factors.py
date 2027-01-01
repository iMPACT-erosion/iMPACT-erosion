"""Keep internally generated Start 6–9 exports in the current Streamlit session."""
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import streamlit as st

FILES = {"rain":"annual.csv","soil":"K_factor.xlsx","ls":"LS_factor.tif","cp":"summary.csv"}


def remember(site, key, label, build):
    name = f"rusle_{key}_{site}"
    if st.button(f"Keep {label} for Start 10", key="keep_"+name):
        filename, payload = build()
        st.session_state[name] = (Path(filename).stem, payload)
    saved = st.session_state.get(name)
    if saved:
        st.caption(f"Saved in this session for {site} · {saved[0]}. Press Keep again after editing.")
        st.page_link("pages/10_S10_RUSLE_Modelling.py", label="Use saved factors in Start 10")


def options(site, key, disk):
    saved = st.session_state.get(f"rusle_{key}_{site}")
    if not saved:
        return disk
    return {f"This session · {saved[0]}": saved[1], **disk}


@contextmanager
def paths(selection):
    # These bytes come exclusively from this app's own lesson exporters.
    resolved = selection.copy()
    with TemporaryDirectory() as work:
        for key, value in selection.items():
            if isinstance(value, bytes):
                with ZipFile(BytesIO(value)) as z:
                    z.extractall(work)
                resolved[key] = next(Path(work).glob("*/"+FILES[key]))
        yield resolved
