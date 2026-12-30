"""Terrain calculations and labelled sections for the Start 2 Streamlit lesson."""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from iMPACTools import drainage_lab as dl


def hollow(floor=96, rim=100, width=5):
    """The nine-cell example from Start 2, with a movable southern edge."""
    survey = np.array([[106, 104, 105], [105, floor, 103], [104, rim, 102]], float)
    surface = dl.flood(survey)[0]
    edge = survey.copy()
    edge[1, 1] = np.inf
    r, c = np.unravel_index(edge.argmin(), edge.shape)
    depth = surface[1, 1] - floor
    return SimpleNamespace(survey=survey, surface=surface, depth=depth, volume=depth*width**2,
                           spill=edge[r, c], exit=(r, c), width=width)


def terrain(folder):
    dem, grid, dx = dl.read_dem(folder, "topo/dem.tif")
    filled = dl.flood(dem)[0]
    depth = filled - dem
    if np.nanmin(depth) < 0 or not np.array_equal(np.isnan(filled), np.isnan(dem)):
        raise ValueError("Check the elevation changes and the survey boundary.")
    raised = np.flatnonzero(depth > 0)
    order = raised[np.argsort(-depth.flat[raised], kind="stable")]
    rows, cols = np.unravel_index(order, dem.shape)
    return SimpleNamespace(site=folder.name, dem=dem, grid=grid, dx=float(dx), filled=filled,
                           depth=depth, rows=rows, cols=cols, volume=float(np.nansum(depth)*dx**2))


def review(data, threshold):
    values = data.depth[data.rows, data.cols]
    selected = values > threshold
    return int(selected.sum()), float(values[selected].sum()*data.dx**2)


def archive(data):
    """Export the complete fill in the format consumed by the Start 3 notebook."""
    buffer = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(
        buffer, "w", compression=zipfile.ZIP_DEFLATED
    ) as out:
        folder = Path(tmp) / f"{data.site}_Fill_Streamlit"
        dl.save_grid(folder, data.site, data.grid,
                     {"dem_fill": (data.filled, "m"), "depth": (data.depth, "m")},
                     dict(cell_m=data.dx, added_m3=data.volume))
        for file in sorted(folder.iterdir()):
            out.write(file, f"{folder.name}/{file.name}")
    return buffer.getvalue()


def grid_svg(z):
    tiles = []
    for (r, c), h in np.ndenumerate(z):
        x, y = 16 + c*138, 50 + r*87
        colour = "#f4cc87" if (r, c) == (1, 1) else ("#bdd6b1" if h > 103 else "#d7e7c7")
        tiles.append(f'<rect x="{x}" y="{y}" width="132" height="81" rx="9" fill="{colour}"/>'
                     f'<text x="{x+66}" y="{y+50}" font-size="29">{h:g}</text>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="440" height="324" viewBox="0 0 440 324">
    <rect width="440" height="324" rx="16" fill="#eff5ed"/>
    <g font-family="Arial,sans-serif" fill="#173e40" font-weight="bold" text-anchor="middle">
    <text x="220" y="32" font-size="20">Height above sea level (m)</text>
    {''.join(tiles)}</g></svg>"""


def section_svg(pit):
    """Schematic section from high ground through the floor to the lowest open edge."""
    r, c = pit.exit
    high, floor, edge = pit.survey[2-r, 2-c], pit.survey[1, 1], pit.spill
    def y(z):
        return 73 + (106-z)*11
    top, bottom, lip = y(high), y(floor), y(edge)
    fill = ""
    if pit.depth > 0:
        fill = f"""<rect x="176" y="{lip}" width="208" height="{bottom-lip}" fill="#9ad7e7"/>
        <path d="M176 {lip}H384" stroke="#146086" stroke-dasharray="8 4" stroke-width="4"/>"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 326" width="560" height="326">
    <defs><linearGradient id="earth" x2="0" y2="1"><stop stop-color="#f0c482"/>
    <stop offset="1" stop-color="#c8814e"/></linearGradient></defs>
    <rect width="560" height="326" rx="16" fill="#eaf4f1"/>
    <g font-family="Arial,sans-serif" fill="#163544" text-anchor="middle" font-weight="bold" font-size="21">
    <text x="280" y="33">Side view · heights in metres</text>
    <path d="M16 {top}H176V{bottom}H384V{lip}H544V275H16Z" fill="url(#earth)"/>
    {fill}
    <path d="M16 {top}H176V{bottom}H384V{lip}H544" stroke="#456b39" stroke-width="6" fill="none"/>
    <text x="96" y="{top-11}">{high:g} m</text>
    <text x="280" y="{bottom+25}">{floor:g} m</text>
    <text x="464" y="{lip-11}">{edge:g} m</text>
    <text x="96" y="306">High side</text><text x="280" y="306">Centre</text>
    <text x="464" y="306">Lowest exit</text></g></svg>"""
