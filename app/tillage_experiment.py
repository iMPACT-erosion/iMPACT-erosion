"""Start 5. Use the same signed rates and export format as the notebook."""
from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from iMPACTools.catchment_maps import read_aligned_maps, cell_area_ha, save_maps
from iMPACTools.tillage_erosion import redistribution


@dataclass(frozen=True)
class Practice:
    depth: float = .15
    density: float = 1.5
    travel: float = 1.
    passes: int = 2
    direction: str = "Both axes"

    @property
    def k(self):
        return self.depth * self.density * self.travel * self.passes


REFERENCE = Practice()
LOSS, GAIN = "#bf452d", "#2172ad"


def orchard(folder):
    maps, grid = read_aligned_maps(folder, {"dem": "topo/dem_catchment.tif"})
    dx = np.sqrt(cell_area_ha(grid) * 10000)
    t = grid["transform"]
    if not np.allclose([t.a, t.b, t.d, t.e], [dx, 0, 0, -dx]):
        raise ValueError("Use a north-up DEM with square cells.")
    return maps["dem"], grid, dx


def simulate(dem, dx, practice):
    rates = redistribution(dem, dx, practice.k, practice.direction)
    removed, deposited = (np.nansum(np.maximum(sign * rates, 0)) * dx**2 / 10000
                          for sign in (1, -1))
    return rates, removed, deposited


def package(site, grid, practice, reference, trial):
    rates, removed, deposited = trial
    record = dict(site=site, **asdict(practice), k_t_m_yr=practice.k,
                  erosion_t_yr=removed, deposition_t_yr=deposited,
                  reduction_pct=100 * (1 - removed / reference[1]),
                  reference_erosion_t_yr=reference[1])
    buf = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        folder = Path(tmp) / f"{site}_Tillage_Streamlit"
        save_maps(folder, grid, {"reference": reference[0], "scenario": rates}, record, "t/ha/yr")
        for path in folder.iterdir():
            archive.write(path, f"{folder.name}/{path.name}")
    return buf.getvalue()


def slope_picture(middle, incoming, outgoing):
    """A fixed vertical scale keeps changes in the centre visible."""
    y = 154 - (middle - 100) * 86
    arrows = []
    for x, level, mass, label in [(136, (68+y)/2, incoming, "In"),
                                   (384, (240+y)/2, outgoing, "Out")]:
        arrows.append(f'<text x="{x}" y="{level-43}" fill="#17494a">{label} {mass:.3f}</text>')
        if mass:
            arrows.append(f'<path d="M{x-36} {level-28} h63" stroke="#14685b" '
                          f'stroke-width="{2+mass*8}" marker-end="url(#tip)"/>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 310">
    <defs><marker id="tip" markerWidth="14" markerHeight="16" refX="10" refY="8"
    markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L14 8L0 16Z" fill="#14685b"/></marker></defs>
    <rect width="520" height="310" rx="18" fill="#f1f7f4"/>
    <path d="M24 68 L260 {y} L496 240 V283 H24Z" fill="#e1bb87"/>
    <path d="M24 68 L260 {y} L496 240" stroke="#865027" stroke-width="7" fill="none"/>
    <path d="M24 68 L496 240" stroke="#52605a" stroke-dasharray="6 6" stroke-width="2"/>
    <g font-family="sans-serif" font-size="19" font-weight="600" text-anchor="middle" fill="#432912">
    {''.join(arrows)}
    <circle cx="260" cy="{y}" r="8" fill="#fff" stroke="#865027" stroke-width="4"/>
    <text x="66" y="146">101 m</text><text x="260" y="{y+47}">{middle:.1f} m</text>
    <text x="449" y="267">99 m</text><text x="404" y="34" fill="#17494a">Tonnes per year</text>
    </g></svg>"""


def rate_map(rates, row, limit):
    fig = go.Figure(go.Heatmap(
        z=np.round(rates, 2), zmin=-limit, zmax=limit, hoverongaps=False,
        colorscale=[[0, GAIN], [.5, "#f7f4eb"], [1, LOSS]],
        colorbar=dict(orientation="h", thickness=10, y=-.03, yanchor="top",
                      len=.78, tickmode="array", tickvals=[-limit, 0, limit],
                      ticktext=[f"Gain {limit:.0f}+", "0", f"Loss {limit:.0f}+"]),
        hovertemplate="Row %{y} · Column %{x}<br>Net loss %{z:+.2f} t/ha/yr<extra></extra>"))
    fig.add_hline(y=row, line_width=2, line_dash="dash", line_color="#22293c")
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x", constrain="domain")
    return fig.update_layout(height=315, margin=dict(l=5, r=5, t=4, b=55))


def transect(dem, reference, trial, row, dx):
    cells = np.flatnonzero(np.isfinite(dem[row]))
    run = slice(cells[0], cells[-1]+1)
    x = np.arange(cells[0], cells[-1]+1) * dx
    z, base, current = (a[row, run] for a in (dem, reference, trial))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.09)
    fig.add_trace(go.Scatter(x=x, y=z, name="Terrain", line_color="#219985",
                             hovertemplate="%{y:.2f} m<extra>Terrain</extra>"), 1, 1)
    fig.add_trace(go.Bar(x=x, y=current, name="Scenario",
                         marker_color=np.where(current > 0, LOSS, GAIN).tolist(),
                         hovertemplate="%{y:+.2f} t/ha/yr<extra>Scenario</extra>"), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=base, name="Reference", line=dict(color="#9984c9", dash="dot"),
                             hovertemplate="%{y:+.2f} t/ha/yr<extra>Reference</extra>"), 2, 1)
    fig.update_yaxes(title_text="Elevation (m)", row=1, col=1)
    fig.update_yaxes(title_text="Loss (t/ha/yr)", row=2, col=1)
    fig.update_xaxes(title_text="Distance east (m)", row=2, col=1)
    return fig.update_layout(height=390, showlegend=False, hovermode="x unified",
                             margin=dict(l=66, r=12, t=16, b=50))
