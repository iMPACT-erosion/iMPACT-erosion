"""Small flow diagrams, mapped contributing areas and Start 4 exports."""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from iMPACTools import drainage_lab as dl


def routes(diagonal_drop):
    """Three downhill neighbours in the order used by drainage_lab.OFFSETS."""
    distances = 5 * np.array([1., np.sqrt(2.), 1.])
    drops = np.array([1., diagonal_drop, .4])
    grades = drops / distances
    d8 = np.zeros(3)
    d8[grades.argmax()] = 1
    return SimpleNamespace(drops=drops, distances=distances, grades=grades,
                           single=d8, split=grades/grades.sum())


def count_svg(reveal):
    cells = []
    for i, letter in enumerate("ABCDEF"):
        x, y = 16 + 156*(i % 3), 16 + 156*(i//3)
        colour = "#f3ca84" if letter == "F" else ("#d5e7cc" if i < 3 else "#b1d6cb")
        value = [1, 2, 1, 1, 2, 6][i] if reveal else ("?" if i == 5 else "+1")
        cells.append(f"""<rect x="{x}" y="{y}" width="130" height="130" rx="14" fill="{colour}"/>
        <text x="{x+108 if letter == 'F' else x+21}" y="{y+30}" font-size="21">{letter}</text>
        <text x="{x+65}" y="{y+79}" font-size="36">{value}</text>""")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="474" height="318" viewBox="0 0 474 318">
    <title>Six cells. A drains to B. D drains to E. B, C and E drain to F.</title>
    <defs><marker id="tip" markerWidth="4" markerHeight="4" refX="3" refY="2" orient="auto">
    <path d="M0 0L4 2L0 4Z" fill="#115f77"/></marker></defs>
    <rect width="474" height="318" rx="18" fill="#edf5f2"/>
    <g font-family="Arial,sans-serif" fill="#133b41" text-anchor="middle" font-weight="bold">
    {''.join(cells)}</g>
    <g stroke="#115f77" stroke-width="5" stroke-linecap="round" marker-end="url(#tip)">
    <path d="M114 81H188"/><path d="M114 237H188"/><path d="M270 237H345"/>
    <path d="M393 115V190"/><path d="M272 116L344 188"/></g></svg>"""


def paths_svg(shares):
    end = [(255, 68), (255, 209), (62, 209)]
    elements = []
    for i, ((x, y), fraction) in enumerate(zip(end, shares)):
        colour = "#116680" if fraction else "#657977"
        width = 3 + fraction*10 if fraction else 1.5
        dash = "none" if fraction else "4 5"
        tx, ty = [(198,68), (207,174), (62,161)][i]
        elements.append(f"""<path d="M62 68L{tx} {ty}" stroke="{colour}" stroke-width="{width}"
            stroke-dasharray="{dash}" marker-end="url(#arrow)"/>
        <rect x="{x-48}" y="{y-39}" width="96" height="78" rx="11"
              fill="{'#b9e1d9' if fraction else '#e1e9e4'}"/>
        <text x="{x}" y="{y-8}" font-size="15">{['East','South-east','South'][i]}</text>
        <text x="{x}" y="{y+20}" font-size="22">{fraction:.1%}</text>""")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="318" height="262" viewBox="0 0 318 262">
    <defs><marker id="arrow" markerUnits="userSpaceOnUse" markerWidth="18" markerHeight="22"
    refX="16" refY="11" orient="auto"><path d="M0 0L18 11L0 22Z" fill="#115f77"/></marker></defs>
    <rect width="318" height="262" rx="16" fill="#f1f6f1"/>
    <g font-family="Arial,sans-serif" fill="#143e46" font-weight="bold" text-anchor="middle">
    {''.join(elements)}
    <circle cx="62" cy="68" r="37" fill="#f3ca84"/><text x="62" y="75" font-size="19">Start</text>
    </g></svg>"""


def load_terrain(folder, from_survey):
    path = "topo/dem.tif" if from_survey else "topo/dem_fill.tif"
    dem, grid, dx = dl.read_dem(folder, path)
    flow = dl.route(dem, dx)
    a, b = [v * dx**2 / 10000 for v in (flow.d8, flow.multi)]
    return SimpleNamespace(site=folder.name, source="Start 2 priority flood" if from_survey else "Supplied DEM",
                           grid=grid, flow=flow, dx=dx, d8=a, multi=b, raised=int((flow.z>dem).sum()),
                           total=len(flow.order)*dx**2/10000)


def channels(data, cutoff):
    """1 = single only, 2 = split only, 3 = both. Match save_flow exactly."""
    classes = (data.d8 > cutoff).astype(int) + 2*(data.multi > cutoff)
    return np.where(np.isfinite(data.flow.z), classes, np.nan)


def export_flow(data, cutoff):
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        dest = Path(tmp)/f"{data.site}_Flow_Streamlit"
        dl.save_flow(dest, data.site, data.grid, data.flow, data.dx, cutoff, data.source)
        for file in sorted(dest.iterdir()):
            archive.write(file, f"{dest.name}/{file.name}")
    return buf.getvalue()
