"""Live D8 catchment preview. A click commits the outlet to the Streamlit lesson."""
import streamlit as st

_CSS = """
  * { box-sizing: border-box; }
  .viewer { container-type:inline-size;
    margin: 0; padding: 0; background: transparent; color: var(--st-text-color, inherit);
    font: 13.5px/1.4 system-ui, -apple-system, sans-serif;
  }
  .grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; align-items: start;
  }
  .panel { display: flex; flex-direction: column; gap: 6px; }
  .title { font-weight: 650; font-size: 14px; text-align: center; opacity: 0.92; }
  .stage { position: relative; width: 100%; border-radius: 8px; overflow: hidden; cursor: crosshair; background: rgba(255,255,255,0.03); }
  canvas { display: block; width: 100%; height: auto; image-rendering: pixelated; }
  .overlay { position: absolute; inset: 0; pointer-events: none; }
  .cbar { height: 12px; border-radius: 3px; width: 88%; margin: 2px auto 0 auto; border: 1px solid rgba(255,255,255,0.22); }
  .ticks { display: flex; justify-content: space-between; width: 88%; margin: 0 auto; font-size: 11px; opacity: 0.78; font-variant-numeric: tabular-nums; }
  .bar {
    margin-top: 10px; padding: 8px 12px; border-radius: 10px;
    background: rgba(13,115,103,0.16); border: 1px solid rgba(13,115,103,0.42);
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    font-variant-numeric: tabular-nums; font-size: 13px;
  }
  .muted { opacity: 0.78; font-size: 12px; }
  .legend-dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:-1px; }
  @container(max-width: 680px) { .grid { grid-template-columns: 1fr; } }
"""

_HTML = """<div class="viewer">
<div class="grid">
  <div class="panel">
    <div class="title">Land draining through each cell (ha)</div>
    <div class="stage" id="leftStage">
      <canvas id="accBase"></canvas>
      <canvas id="accOver" class="overlay"></canvas>
    </div>
    <div class="cbar" id="accBar"></div>
    <div class="ticks" id="accTicks"></div>
  </div>
  <div class="panel">
    <div class="title">Selected catchment · elevation (m)</div>
    <div class="stage">
      <canvas id="elevBase"></canvas>
      <canvas id="elevOver" class="overlay"></canvas>
    </div>
    <div class="cbar" id="elevBar"></div>
    <div class="ticks" id="elevTicks"></div>
  </div>
</div>
<div class="bar">
  <span id="lockedInfo">Locked outlet: —</span>
  <span id="hoverInfo" class="muted">Move over the blue map to preview. Tap to select.</span>
</div>
</div>"""

_JS = """export default function ({parentElement, data: D, setTriggerValue}) {
const get = id => parentElement.querySelector("#" + id);
const W = D.w, H = D.h, N = W * H;

// Build upstream adjacency once (< 2 ms)
const kids = new Array(N);
for (let i = 0; i < N; i++) kids[i] = [];
for (let i = 0; i < N; i++) {
  const dst = D.dn[i];
  if (dst >= 0 && dst < N) kids[dst].push(i);
}

// Colormaps matching matplotlib Blues & terrain
const BLUES = [
  [0.0, [247,251,255]], [0.25, [198,219,239]], [0.5, [107,174,214]],
  [0.75, [33,113,181]], [1.0, [8,48,107]]
];
const TERRAIN = [
  [0.00, [51,51,153]], [0.15, [0,128,192]], [0.25, [0,192,96]],
  [0.45, [160,208,96]], [0.55, [240,240,144]], [0.75, [139,98,84]],
  [0.90, [176,160,160]], [1.00, [250,250,250]]
];
function sample(stops, t) {
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i], [t1, c1] = stops[i + 1];
    if (t >= t0 && t <= t1) {
      const f = (t - t0) / (t1 - t0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f)
      ];
    }
  }
  return stops[stops.length - 1][1];
}
function cssGrad(stops) {
  return "linear-gradient(to right," + stops.map(([t, c]) => `rgb(${c[0]},${c[1]},${c[2]}) ${t*100}%`).join(",") + ")";
}
get("accBar").style.background = cssGrad(BLUES);
get("accTicks").innerHTML = [0,.5,1].map(t=>`<span>${(D.ha*10**(t*D.amax)).toFixed(4)}</span>`).join("");
get("elevBar").style.background = cssGrad(TERRAIN);
get("elevTicks").innerHTML = `<span>${D.zmin.toFixed(0)}</span><span>${((D.zmin+D.zmax)*0.5).toFixed(0)}</span><span>${D.zmax.toFixed(0)}</span>`;

const accBase = get("accBase");
const accOver = get("accOver");
const elevBase = get("elevBase");
const elevOver = get("elevOver");
[accBase, elevBase].forEach(c => { c.width = W; c.height = H; });
// High-res overlay so boundary lines and red circle stay razor sharp
const S = Math.max(2, Math.min(5, Math.floor(620 / Math.max(W, H))));
[accOver, elevOver].forEach(c => { c.width = W * S; c.height = H * S; });

// Render static D8 base once
const accCtx = accBase.getContext("2d");
const accImg = accCtx.createImageData(W, H);
for (let i = 0; i < N; i++) {
  const v = D.la[i];
  const o = i * 4;
  if (v === null) { accImg.data[o+3] = 0; continue; }
  const rgb = sample(BLUES, D.amax > 0 ? v / D.amax : 0);
  accImg.data[o] = rgb[0]; accImg.data[o+1] = rgb[1]; accImg.data[o+2] = rgb[2]; accImg.data[o+3] = 255;
}
accCtx.putImageData(accImg, 0, 0);

// Fast reusable BFS basin tracer
const seen = new Int32Array(N);
let stamp = 0;
function getBasin(root) {
  stamp++;
  const stack = [root];
  seen[root] = stamp;
  let head = 0;
  while (head < stack.length) {
    const u = stack[head++];
    const ch = kids[u];
    for (let k = 0; k < ch.length; k++) {
      const v = ch[k];
      if (seen[v] !== stamp) { seen[v] = stamp; stack.push(v); }
    }
  }
  return stack;
}

function drawBoundary(ctx, cells, mark, stroke, fillAlpha) {
  if (fillAlpha > 0) {
    ctx.fillStyle = `rgba(255, 166, 0, ${fillAlpha})`;
    for (let i = 0; i < cells.length; i++) {
      const idx = cells[i];
      ctx.fillRect((idx % W) * S, Math.floor(idx / W) * S, S, S);
    }
  }
  ctx.strokeStyle = stroke;
  ctx.lineWidth = Math.max(1.6, S * 0.48);
  ctx.beginPath();
  for (let i = 0; i < cells.length; i++) {
    const idx = cells[i];
    const r = Math.floor(idx / W), c = idx % W;
    const x = c * S, y = r * S;
    if (r === 0 || seen[idx - W] !== mark) { ctx.moveTo(x, y); ctx.lineTo(x + S, y); }
    if (r === H - 1 || seen[idx + W] !== mark) { ctx.moveTo(x, y + S); ctx.lineTo(x + S, y + S); }
    if (c === 0 || seen[idx - 1] !== mark) { ctx.moveTo(x, y); ctx.lineTo(x, y + S); }
    if (c === W - 1 || seen[idx + 1] !== mark) { ctx.moveTo(x + S, y); ctx.lineTo(x + S, y + S); }
  }
  ctx.stroke();
}

function drawOutletRing(ctx, idx, color, radiusScale) {
  const r = Math.floor(idx / W), c = idx % W;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2.0, S * 0.65);
  ctx.beginPath();
  ctx.arc((c + 0.5) * S, (r + 0.5) * S, Math.max(5.5, S * radiusScale), 0, Math.PI * 2);
  ctx.stroke();
}

let lockedIdx = D.initIdx;
let lockedCells = [];
let hoverIdx = -1;

const elevCtx = elevBase.getContext("2d");
const elevImg = elevCtx.createImageData(W, H);
const aOver = accOver.getContext("2d");
const eOver = elevOver.getContext("2d");

function renderLocked(idx) {
  lockedIdx = idx;
  lockedCells = getBasin(idx);

  elevImg.data.fill(0);
  const span = Math.max(1e-6, D.zmax - D.zmin);
  for (let i = 0; i < lockedCells.length; i++) {
    const u = lockedCells[i];
    const z = D.z[u];
    if (z === null) continue;
    const rgb = sample(TERRAIN, (z - D.zmin) / span);
    const o = u * 4;
    elevImg.data[o] = rgb[0]; elevImg.data[o+1] = rgb[1]; elevImg.data[o+2] = rgb[2]; elevImg.data[o+3] = 255;
  }
  elevCtx.putImageData(elevImg, 0, 0);

  eOver.clearRect(0, 0, elevOver.width, elevOver.height);
  drawOutletRing(eOver, idx, "#c12929", 1.9);

  const r = Math.floor(idx / W), c = idx % W;
  get("lockedInfo").innerHTML =
    `<span class="legend-dot" style="background:#c12929"></span><strong>Locked outlet (${r}, ${c})</strong> &nbsp;|&nbsp; ${lockedCells.length.toLocaleString()} cells &nbsp;|&nbsp; ${(lockedCells.length * D.ha).toFixed(4)} ha`;

  renderOverlay(-1);
}

function renderOverlay(hIdx) {
  aOver.clearRect(0, 0, accOver.width, accOver.height);
  if (D.mainPath) {
    aOver.beginPath();
    for (const id of D.mainPath) {
      aOver.lineTo((id % W + .5)*S, (Math.floor(id/W) + .5)*S);
    }
    aOver.strokeStyle = "#00b7af";
    aOver.lineWidth = Math.max(2, S * .65);
    aOver.stroke();
  }
  // 1) Locked catchment boundary (crisp red-coral)
  const lCells = getBasin(lockedIdx);
  drawBoundary(aOver, lCells, stamp, "rgba(214, 58, 58, 0.92)", 0.0);
  drawOutletRing(aOver, lockedIdx, "#c12929", 1.9);

  // 2) Live hover catchment boundary (bright gold/amber with soft fill)
  if (hIdx >= 0 && D.z[hIdx] !== null) {
    const hCells = getBasin(hIdx);
    drawBoundary(aOver, hCells, stamp, "#ffd166", 0.16);
    drawOutletRing(aOver, hIdx, "#ffd166", 1.45);
    const hr = Math.floor(hIdx / W), hc = hIdx % W;
    get("hoverInfo").innerHTML =
      `<span class="legend-dot" style="background:#ffd166"></span>Hover (${hr}, ${hc}): <strong>${hCells.length.toLocaleString()}</strong> cells (${(hCells.length * D.ha).toFixed(4)} ha)`;
  } else {
    get("hoverInfo").textContent = "Move over the blue map to preview. Tap to select.";
  }
}

function cellFromEvent(e) {
  const rect = accOver.getBoundingClientRect();
  const c = Math.floor(((e.clientX - rect.left) / rect.width) * W);
  const r = Math.floor(((e.clientY - rect.top) / rect.height) * H);
  if (r < 0 || r >= H || c < 0 || c >= W) return -1;
  if (D.mainPath) {
    let best = -1, distance = Infinity;
    for (const id of D.mainPath) {
      const d = (c-id%W)**2 + (r-Math.floor(id/W))**2;
      if (d < distance) { best = id; distance = d; }
    }
    return best;
  }
  const idx = r * W + c;
  return D.z[idx] === null ? -1 : idx;
}

const events = new AbortController();
const listen = (type, fn) => get("leftStage").addEventListener(type, fn, {signal:events.signal});
let pendingRaf = false;
listen("mousemove", e => {
  const pos = cellFromEvent(e);
  const idx = pos === lockedIdx ? -1 : pos;
  if (idx === hoverIdx) return;
  hoverIdx = idx;
  if (!pendingRaf) {
    pendingRaf = true;
    requestAnimationFrame(() => {
      if (!events.signal.aborted) renderOverlay(hoverIdx);
      pendingRaf = false;
    });
  }
});
listen("mouseleave", () => {
  hoverIdx = -1;
  renderOverlay(-1);
});
listen("click", e => {
  const idx = cellFromEvent(e);
  if (idx >= 0 && idx !== lockedIdx) {
    hoverIdx = -1;
    renderLocked(idx);
    setTriggerValue("picked", idx);
  }
});

renderLocked(lockedIdx);
return () => events.abort();
}"""

viewer = st.components.v2.component(
    "impact_catchment_preview", html=_HTML, css=_CSS, js=_JS
) if hasattr(st.components, "v2") else None
