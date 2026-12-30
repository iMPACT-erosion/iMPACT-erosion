"""Catchment boundaries, matched gauges and notebook-compatible spatial exports."""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from iMPACTools import drainage_lab as dl
from flow_experiment import load_terrain


def prepare(folder, source):
    if source in ("Supplied surface", "Repeat the Start 2 fill"):
        data = load_terrain(folder, source == "Repeat the Start 2 fill")
    else:
        dem, grid, dx = dl.read_dem(folder, Path(source).resolve())
        flow = dl.route(dem, dx)
        data = SimpleNamespace(site=folder.name, grid=grid, dx=dx, source=Path(source).parent.name,
                               flow=flow, raised=int((flow.z > dem).sum()))
    flow = data.flow
    ranked = flow.order[np.argsort(-flow.d8.flat[flow.order], kind="stable")]
    ranks = np.zeros(flow.z.size, dtype=int)
    ranks[ranked] = np.arange(1, len(ranked)+1)
    data.ranked, data.ranks = ranked, ranks
    data.cell_ha = data.dx**2/10000
    # Compare neighbouring cells on the main stem where another branch adds most land.
    main = np.full(flow.z.size, -1, dtype=int)
    for src in ranked:
        dst = flow.downstream[src]
        if dst >= 0 and main[dst] < 0:
            main[dst] = src
    junctions = np.flatnonzero(main >= 0)
    added = flow.d8.ravel()[junctions] - flow.d8.ravel()[main[junctions]]
    if len(added) and added.max() > 1:
        after = int(junctions[added.argmax()])
        data.pair = int(main[after]), after
    else:
        data.pair = None
    return data


def map_data(data):
    z = data.flow.z
    counts = data.flow.d8
    return dict(w=z.shape[1], h=z.shape[0], ha=data.cell_ha, zmin=float(np.nanmin(z)),
                zmax=float(np.nanmax(z)), amax=float(np.log10(np.nanmax(counts))),
                z=[round(float(v), 3) if np.isfinite(v) else None for v in z.flat],
                la=[round(float(v), 4) if np.isfinite(v) else None for v in np.log10(counts).flat],
                dn=data.flow.downstream.tolist())


def delineate(data, outlet):
    if not 0 <= outlet < data.flow.z.size or not data.ranks[outlet]:
        raise ValueError("Select an outlet inside the terrain.")
    inside = dl.basin(data.flow, outlet)
    local = dl.route(np.where(inside, data.flow.z, np.nan), data.dx)
    return SimpleNamespace(inside=inside, flow=local, outlet=outlet, area=inside.sum()*data.cell_ha,
                           d8=local.d8*data.dx**2/10000, multi=local.multi*data.dx**2/10000)


def export_basin(data, basin, cutoff):
    r, c = np.unravel_index(basin.outlet, basin.inside.shape)
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        dest = Path(tmp)/f"{data.site}_Catchment_{r}_{c}"
        dl.save_flow(dest, data.site, data.grid, basin.flow, data.dx, cutoff,
                     data.source, (int(r), int(c)))
        for file in sorted(dest.iterdir()):
            archive.write(file, f"{dest.name}/{file.name}")
    return buf.getvalue()


def branches_svg(gauge):
    """Two tributaries with three and two cells, plus a junction and an outlet."""
    nodes = [(93,49), (140,128), (185,207), (377,128), (322,207), (253,290), (253,377)]
    links = [(0,1),(1,2),(2,5),(3,4),(4,5),(5,6)]
    chosen = 2 if gauge == "A" else 5
    lines, dots = [], []
    for a,b in links:
        x,y = nodes[a]
        u,v = nodes[b]
        lines.append(f'<path d="M{x} {y}L{u} {v}" stroke="#387f97" stroke-width="9"/>')
    for i,(x,y) in enumerate(nodes):
        colour = "#9bd5c3" if i <= chosen else "#fffdf3"
        dots.append(f'<rect x="{x-26}" y="{y-26}" width="52" height="52" rx="10" '
                    f'fill="{colour}" stroke="#285b60" stroke-width="2"/>')
        if i in (2,5):
            dots.append(f'<text x="{x}" y="{y+9}">{"A" if i == 2 else "B"}</text>')
        else:
            dots.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#285b60"/>')
    x,y = nodes[chosen]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="480" height="430" viewBox="0 0 480 430">
    <rect width="480" height="430" rx="20" fill="#edf5eb"/>
    <path d="M0 116Q208 -17 260 65T480 72V0H0Z" fill="#ccdfc0"/>
    <path d="M0 260Q130 238 172 430H0Z M480 225Q377 267 328 430H480Z" fill="#dbe6be"/>
    <g font-family="Arial,sans-serif" fill="#153e48" text-anchor="middle" font-weight="bold" font-size="26">
    {''.join(lines)}{''.join(dots)}
    <circle cx="{x}" cy="{y}" r="38" stroke="#bc4327" stroke-width="5" fill="none"/>
    <text x="383" y="338" font-size="20">Downstream</text>
    <path d="M383 352v43m-12-13 12 13 12-13" fill="none" stroke="#153e48" stroke-width="4"/>
    </g></svg>"""
