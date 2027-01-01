"""Start 8 · Fixed hillslope comparisons, selection maps and notebook exports."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import streamlit as st

from iMPACTools.catchment_maps import save_maps
from iMPACTools.dem_analysis import ls_factor
from iMPACTools.rusle_viewer import _layer
from iMPACTools.structural import quadratic_s


def factors(t, routing):
    length, steep, raw = ls_factor(t.slope, t.counts[routing], t.dx)
    quad = quadratic_s(t.slope)
    layers = {"L": length, "S": steep, "LS_factor": raw, "LS_quadratic": length * quad}
    return {name: np.where(t.hills, layer, np.nan) for name, layer in layers.items()}


def top_cells(values, hills, n):
    ids = np.flatnonzero(hills)
    result = np.zeros_like(hills)
    result.flat[ids[np.argsort(-values.flat[ids], kind="stable")[:n]]] = True
    return result


def selection_map(first, second, hills):
    codes = first.astype(int) + 2 * second.astype(int)
    rgba = np.array([[208, 221, 217, 255], [39, 130, 170, 255],
                     [223, 119, 43, 255], [109, 58, 147, 255]], dtype=np.uint8)[codes]
    rgba[~hills, 3] = 0
    return rgba


def package(site, routing, t, layers):
    settings = dict(site=site, routing=routing, mask="stream_mask_D8", width_m=t.dx,
                    steepness="McCool piecewise", alternative_S="Wischmeier and Smith quadratic",
                    length_model="incremental, one-cell contour width",
                    area_ha=t.hills.sum()*t.ha, mean_LS=np.nanmean(layers["LS_factor"]))
    folder = f"{site}_LS_{routing}_Streamlit"
    buf = BytesIO()
    with TemporaryDirectory() as work, ZipFile(buf, "w", ZIP_DEFLATED) as z:
        dest = Path(work) / folder
        save_maps(dest, t.grid, layers, settings, "dimensionless")
        for path in dest.iterdir():
            z.write(path, f"{folder}/{path.name}")
    return folder + ".zip", buf.getvalue()


def slopes_svg(length=100, grade=6):
    """Both side views use the same horizontal and vertical scales."""
    def panel(y, label, metres, slope, colour):
        x = 25 + 2.8 * metres
        drop = 2.8 * metres * slope / 100
        return f"""<text x="25" y="{y-15}">{label} · {metres:g} m at {slope:g}%</text>
        <path d="M25 {y} H{x} V{y+drop}" stroke="#697f85" stroke-dasharray="4 3" fill="none"/>
        <path d="M25 {y} L{x} {y+drop} V{y+drop+13} H25 Z" fill="{colour}" opacity=".28"/>
        <path d="M25 {y} L{x} {y+drop}" stroke="{colour}" stroke-width="5"/>
        <circle cx="{x}" cy="{y+drop}" r="5" fill="{colour}"/>
        <text x="448" y="{y-15}" text-anchor="end" fill="{colour}">Drop {metres*slope/100:.1f} m</text>"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 472 {int(178+length*grade*.028)}">
    <rect width="100%" height="100%" rx="14" fill="#eff7f5"/>
    <g font-family="sans-serif" font-weight="600" font-size="17" fill="#183c42">
    {panel(47, "A", 20, 12, "#a94e20")}
    {panel(133, "B", length, grade, "#087567")}</g></svg>"""


def layer_data(values, palette, units, digits=2):
    valid = np.flatnonzero(np.isfinite(values))
    high = max(1e-8, float(np.nanpercentile(values, 98)))
    data = _layer(values, palette, units, 0, high, digits)
    data.update(width=values.shape[1], height=values.shape[0],
                values={str(i): f"{values.flat[i]:.{digits}f}" for i in valid})
    return data


# The map sends only valid flat cell indices. Python owns the two selections.
viewer = st.components.v2.component(
    "impact_topographic_cells",
    html="""<div class="map"><img alt="Hillslope grid, north at top. Use the cell numbers below for keyboard selection.">
    <span class="a">A</span><span class="b">B</span></div>
    <div class="range"></div><div class="scale"><span></span><b></b><span></span></div>
    <div class="info" role="status"></div>""",
    css="""
    .map {position:relative;max-width:680px;margin:auto;cursor:crosshair}
    img {width:100%;display:block;image-rendering:pixelated}
    .map span {position:absolute;pointer-events:none;transform:translate(-50%,-50%);border-radius:50%;
      height:8px;width:8px;border:2px solid white;box-shadow:0 0 0 2px #172b4d;font-size:0}
    .map span::after {position:absolute;left:50%;transform:translateX(-50%);font:700 13px/20px sans-serif;
      color:white;background:#172b4d;text-align:center;border-radius:4px;width:20px}
    .a::after {content:"A";bottom:14px}.b::after {content:"B";top:14px}
    .range {height:10px;border-radius:5px;margin:12px auto 4px;max-width:440px}
    .scale {display:flex;justify-content:space-between;font-size:13px;max-width:440px;margin:auto}
    .info {text-align:center;min-height:1.6em;font-size:14px;margin-top:8px}
    """,
    js="""export default function({parentElement:root,data:d,setTriggerValue}){
      const find = s=>root.querySelector(s), img=find('img'), info=find('.info');
      img.src=d.png; img.width=d.width; img.style.aspectRatio=d.width+'/'+d.height;
      img.draggable=false;
      find('.range').style.background='linear-gradient(to right,'+d.colors.join(',')+')';
      find('.scale span').textContent=d.lo;
      find('.scale b').textContent=d.units;
      find('.scale span:last-child').textContent=d.hi;
      for(const tag of ['a','b']){
        const i=d[tag], marker=find('.'+tag);
        marker.style.left=100*(i%d.width+.5)/d.width+'%';
        marker.style.top=100*(Math.floor(i/d.width)+.5)/d.height+'%';
      }
      function inspect(e){
        const r=img.getBoundingClientRect();
        const x=Math.floor((e.clientX-r.left)*d.width/r.width);
        const y=Math.floor((e.clientY-r.top)*d.height/r.height);
        const i=y*d.width+x;
        if(x<0||x>=d.width||!(i in d.values)){
          info.textContent='Choose a coloured hillslope cell.';return;
        }
        info.textContent='Row '+y+' · Column '+x+' · '+d.units+' '+d.values[i];
        return i;
      }
      img.onpointermove=inspect;
      img.onclick=e=>{const i=inspect(e);if(i!==undefined)setTriggerValue('picked',i)};
      return ()=>{img.onpointermove=null;img.onclick=null};
    }""")
