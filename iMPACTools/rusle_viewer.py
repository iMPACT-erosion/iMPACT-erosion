"""Local, browser-side cell selection for the iMPACT-Start RUSLE notebook."""

import base64
import html
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_hex
import numpy as np
from IPython.display import display


def _layer(values, palette, units, low, high, decimals):
    cmap = plt.get_cmap(palette)
    rgba = cmap(Normalize(low, high, clip=True)(np.ma.masked_invalid(values)))
    buffer = io.BytesIO()
    plt.imsave(buffer, rgba, format="png", origin="upper")
    return dict(
        png="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(),
        colors=[to_hex(cmap(x)) for x in np.linspace(0, 1, 21)],
        units=units,
        lo=f"{low:.{decimals}f}",
        hi=f"{high:.{decimals}f}" + ("+" if np.nanmax(values) > high else ""),
    )


def explore_cells(site, K, LS, A, R, C, P, cell_ha):
    """Show linked maps. Local what-if changes never modify the baseline."""
    valid = np.isfinite(K) & np.isfinite(LS) & np.isfinite(A)
    layers = {
        "K": _layer(K, "YlGn", "K · Soil erodibility", np.nanmin(K), np.nanmax(K), 5),
        "LS": _layer(LS, "YlOrBr", "LS · Topography", 0, np.nanpercentile(LS, 98), 2),
        "A": _layer(A, "YlOrRd", "A · t/ha/yr", 0, np.nanpercentile(A, 98), 2),
    }
    cells = {int(i): [float(x.flat[i]) for x in (K, LS, A)] for i in np.flatnonzero(valid)}
    data = dict(site=site, width=A.shape[1], height=A.shape[0], cells=cells,
                layers=layers, R=R, C=C, P=P, ha=cell_ha)
    show_explorer(data)


def show_explorer(data):
    """Render a self-contained map with linked cell and reference selectors."""
    template = Path(__file__).with_name("rusle_cell_explorer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    page = template.replace("__RUSLE_DATA__", payload)
    frame = (
        '<iframe title="RUSLE cell explorer" sandbox="allow-scripts" '
        'style="width:100%;height:565px;border:0" srcdoc="'
        + html.escape(page, quote=True) + '"></iframe>'
    )
    display({"text/html": frame}, raw=True)
