"""Start 4 · Move a gauge and test the resulting catchment boundary."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT, clean_plotly, list_sites
from lesson_ui import finish, lesson_header, predict
from catchment_experiment import branches_svg, delineate, export_basin, map_data, prepare
from catchment_viewer import viewer
from flow_experiment import channels


@st.cache_resource(max_entries=4, show_spinner="Tracing the drainage network…")
def terrain(site, source):
    # Shared read-only terrain. The selected outlet belongs to each user's session.
    data = prepare(ROOT / "Case_studies" / site, source)
    return data, map_data(data)


@st.cache_data(max_entries=5, show_spinner="Tracing upstream cells…")
def trace(site, source, outlet):
    return delineate(terrain(site, source)[0], outlet)


@st.cache_data(max_entries=2, show_spinner="Preparing maps and routing tables…")
def download(site, source, outlet, cutoff):
    return export_basin(terrain(site, source)[0], trace(site, source, outlet), cutoff)


def read():
    st.subheader("Which land feeds the gauge?", anchor=False)
    picture, question = st.columns([1.12, 1], gap="medium")
    with question:
        st.write("The stream flows down the picture. Each square contributes the same area. "
                 "The **catchment** includes the gauge square and every square that drains to it.")
        predict("Move from A to B, where two streams meet. How many squares will contribute at B?", {
            "4 squares": "You counted the three at A and the new square. Follow the branch on the right too.",
            "6 squares": "",
            "7 squares": "The last square lies downstream of B. Its water cannot travel uphill to the gauge.",
        }, "6 squares", "Yes. Three squares reach A, two more arrive from the right and B adds its own area.", "basin_guess")
        gauge = st.radio("Place the gauge", ["A", "B"], horizontal=True)
        st.write("**A · 3 squares** on the left branch." if gauge == "A" else
                 "**B · 6 squares**. Moving just one square doubles the area.")
    with picture:
        st.image(branches_svg(gauge), width="stretch")
        st.caption("The red ring marks the gauge. Green squares drain to it. White squares do not.")
        with st.expander("Read the sketch as text"):
            st.write("Two squares flow to A. A and a second branch of two squares meet at B. "
                     "One more square lies below B.")
    st.info("Next · Open **2 · Move**. Find out how much land one step adds in an olive grove.")


def select_rank(key, value):
    st.session_state[key] = int(value)


def move():
    st.subheader("Move the outlet", anchor=False)
    a, b = st.columns(2)
    sites = list_sites("topo/dem_fill.tif")
    previous = st.session_state.get("s3_flow", {})
    last = previous.get("site", st.session_state.get("s2_orchard"))
    site = a.selectbox("Orchard", sites, index=sites.index(last) if last in sites else 0,
                       format_func=lambda s: {"Montefrio": "Montefrío", "SantaCruz": "Santa Cruz"}.get(s, s))
    runs = ROOT / "iMPACT-Start" / "results"
    choices = {"Supplied surface": "Supplied surface", "Repeat the Start 2 fill": "Repeat the Start 2 fill"}
    for kind in ("Fill", "Flow"):
        for path in sorted(runs.glob(f"{site}_{kind}_*/dem_fill.tif"), reverse=True):
            choices[path.parent.name] = str(path)
    initial = previous.get("source","Repeat the Start 2 fill") if site==last else "Supplied surface"
    name = b.selectbox("Terrain", list(choices), index=list(choices).index(initial), key=f"terrain_{site}")
    source = choices[name]
    data, payload = terrain(site, source)
    prefix = f"gauge_{site}_{name}"
    rank_key, map_key = prefix+"_rank", prefix+"_map"
    linked = previous.get("site")==site and previous.get("source")==source
    initial_rank = 1
    if linked:
        position = np.ravel_multi_index((previous["row"],previous["col"]),data.flow.z.shape)
        initial_rank = max(1,int(data.ranks[position]))
        st.caption(f"Start 3 · row {previous['row']}, column {previous['col']} · {previous['cutoff']:.2f} ha threshold.")
    st.write("Try **A** on a tributary, "
             "then **B** one cell downstream. Predict how much the boundary will grow.")
    a, b, reset = st.columns(3)
    if data.pair:
        before, after = data.pair
        a.button("A · Above junction", on_click=select_rank, args=(rank_key, data.ranks[before]))
        b.button("B · At junction", on_click=select_rank, args=(rank_key, data.ranks[after]))
    reset.button("Largest area", on_click=select_rank, args=(rank_key, 1))
    st.session_state.setdefault(rank_key, initial_rank)
    rank = st.number_input("Outlet rank by upstream area", 1, len(data.ranked), key=rank_key,
                           help="Try 1, 10 and 100. Consecutive ranks can be far apart on the map.")
    outlet = int(data.ranked[rank-1])
    r, c = np.unravel_index(outlet, data.flow.z.shape)
    if viewer is not None:
        st.caption("Move over the blue map to preview a boundary in gold. Click or tap to select it in red. "
                   "The elevation map shows just the selected catchment.")
        def picked():
            value = st.session_state[map_key].picked
            if isinstance(value, int) and 0 <= value < len(data.ranks) and data.ranks[value]:
                select_rank(rank_key, data.ranks[value])
        viewer(data=dict(payload, initIdx=outlet), key=map_key, on_picked_change=picked)
    else:
        st.caption("Change the outlet rank above. The live hover map requires Streamlit with components v2.")
        fig = go.Figure(go.Heatmap(z=np.log10(data.flow.d8), colorscale="Blues", showscale=False))
        fig.add_scatter(x=[c], y=[r], marker_color="red")
        fig.update_yaxes(autorange="reversed", scaleanchor="x")
        st.plotly_chart(clean_plotly(fig), width="stretch")
    st.write(f"**Selected outlet · row {r}, column {c}** · "
             f"{data.flow.d8[r,c]*data.cell_ha:.4f} ha. Rows and columns start at zero.")
    if data.pair and outlet in data.pair:
        areas = data.flow.d8.ravel()[list(data.pair)]*data.cell_ha
        pos = np.array(np.unravel_index(data.pair, data.flow.z.shape))
        distance = np.linalg.norm(pos[:, 1]-pos[:, 0])*data.dx
        st.success(f"A drains {areas[0]:.4f} ha and B drains {areas[1]:.4f} ha. "
                   f"Moving {distance:.2f} m adds **{areas[1]-areas[0]:.4f} ha**, including B itself.")
    st.info("Next · Open **3 · Test** to check this boundary against the flow counts from Start 3.")
    return data, source, outlet


def test(data, basin):
    st.subheader("Does the boundary add up?", anchor=False)
    r, c = np.unravel_index(basin.outlet, basin.inside.shape)
    flow = data.flow
    n = int(basin.inside.sum())
    multi = flow.multi[r,c] * data.cell_ha
    st.write(f"At **row {r}, column {c}**, follow each single flow path (D8) backwards. "
             "Count all squares that eventually reach the selected point.")
    a, b, d = st.columns(3)
    a.metric("Squares inside", f"{n:,}")
    b.metric("D8 accumulation", f"{int(flow.d8[r,c]):,}")
    d.metric("Catchment area", f"{basin.area:.4f} ha")
    st.write(f"Each square covers {data.dx:g} × {data.dx:g} m. "
             f"Dividing {n:,} × {data.dx**2:g} m² by 10,000 gives **{basin.area:.4f} hectares**.")
    if basin.inside[[0,-1],:].any() or basin.inside[:,[0,-1]].any():
        st.warning("The catchment touches the edge of the survey. Check for contributing land beyond the map.")
    st.markdown("**What if water can split?**")
    st.write(f"On the full survey, multiple flow sends the equivalent of **{multi:.4f} ha** "
             f"to this cell, a difference of **{multi-basin.area:+.4f} ha** from D8. "
             "A fraction of a cell can drain to each of several outlets. This comparison keeps the D8 boundary fixed.")
    with st.expander("How was the terrain prepared?"):
        st.write(f"{data.source} · {data.raised:,} cells raised before tracing. "
                 "The algorithm assigns one downstream neighbour to each draining square. "
                 "Cells on flat ground follow the route recorded during filling.")
        st.write("We recompute both flow networks inside the selected boundary for the next step. "
                 "Edge cells can lose neighbours, so the local results may differ from full-survey values.")
    if n > 1 and st.checkbox("Explore the catchment in 3D"):
        rows, cols = np.where(basin.inside)
        ys = slice(rows.min(), rows.max()+1)
        xs = slice(cols.min(), cols.max()+1)
        fig = go.Figure(go.Surface(z=basin.flow.z[ys,xs], x=np.arange(xs.start,xs.stop)*data.dx,
                                   y=-np.arange(ys.start,ys.stop)*data.dx,
                                   surfacecolor=np.log10(basin.flow.d8[ys,xs]), colorscale="Blues",
                                   showscale=False, hoverinfo="skip"))
        fig.add_scatter3d(x=[c*data.dx], y=[-r*data.dx], z=[flow.z[r,c]], mode="markers",
                          marker=dict(size=5, color="#ce3625"), name="Gauge")
        fig.update_layout(scene=dict(aspectmode="data", xaxis_title="East (m)", yaxis_title="North (m)",
                                     zaxis_title="Height (m)"))
        st.plotly_chart(clean_plotly(fig, 400), width="stretch")
        st.caption("Drag to rotate. Darker blue marks a larger upstream area. Distances are relative to the upper left cell.")
    st.info("Next · Open **4 · Decide**. Which land would you retain for modelling hillslope erosion?")


def decide(data, source, basin):
    st.subheader("Separate hillslopes from channels", anchor=False)
    r, c = np.unravel_index(basin.outlet, basin.inside.shape)
    st.write(f"Your catchment drains to **row {r}, column {c}**. A possible channel starts where the "
             "upstream area exceeds the threshold. Halve the threshold and watch the land available for hillslope modelling.")
    flow = st.session_state.get("s3_flow", {})
    linked = flow.get("site")==data.site and flow.get("source")==source
    cutoff = st.slider("Channel threshold (ha)", .05, 3., flow["cutoff"] if linked else .50, .05,
                       key=f"s4_threshold_{data.site}_{source}")
    if basin.area <= cutoff:
        st.info("This catchment is too small to exceed the threshold. Lower it or select a larger area in Move.")
    classes = channels(basin, cutoff)
    rows, cols = np.where(basin.inside)
    ys, xs = slice(rows.min(),rows.max()+1), slice(cols.min(),cols.max()+1)
    a, b = st.columns(2)
    for col, method, area in [(a, "D8", basin.d8), (b, "Multiple paths", basin.multi)]:
        hills = basin.inside & (area <= cutoff)
        col.metric(f"{method} · hillslopes", f"{hills.sum()*data.cell_ha:.4f} ha")
    shades = ["#d0e0be", "#bd561b", "#12897a", "#234679"]
    scale = [[v, shade] for i,shade in enumerate(shades) for v in (i/4, (i+1)/4)]
    fig = go.Figure(go.Heatmap(x=np.arange(xs.start,xs.stop), y=np.arange(ys.start,ys.stop),
                               z=classes[ys,xs], zmin=-.5, zmax=3.5, colorscale=scale,
                               text=np.array(["Hillslope", "D8 only", "Multiple only", "Both"])[
                                   np.nan_to_num(classes[ys,xs]).astype(int)],
                               hovertemplate="Row %{y} · column %{x}<br>%{text}<extra></extra>",
                               showscale=False, hoverongaps=False))
    fig.add_scatter(x=[c], y=[r], mode="markers", marker=dict(symbol="circle-open", color="#db3022",
                    size=14, line_width=3), hovertemplate="Outlet<extra></extra>")
    fig.update_yaxes(autorange="reversed", scaleanchor="x", visible=False)
    fig.update_xaxes(visible=False)
    fig.update_layout(showlegend=False)
    st.plotly_chart(clean_plotly(fig, 355), width="stretch")
    st.caption("Pale green · hillslope in both models. Orange · D8 channel only. Teal · multiple flow channel only. "
               "Dark blue · both show a channel. Red ring · your gauge.")
    st.write(f"The methods disagree on **{np.isin(classes,[1,2]).sum():,} squares**. "
             "Changing the threshold changes the channel masks while the outer boundary stays fixed.")
    predict("You need to monitor both branches. Where should the gauge go?", {
        "On the larger branch above the junction.": "The other branch joins below your gauge.",
        "Just below the junction, after checking the site.": "",
        "Wherever the channel threshold is lowest.": "A mapping threshold cannot change which branches feed a gauge.",
    }, "Just below the junction, after checking the site.",
       "Yes. Confirm that both branches reach the gauge. Check the actual channel, road crossings and survey coverage.",
       "gauge_advice")
    with st.expander("Save this catchment"):
        st.write("The ZIP includes the selected terrain, slope, direction, both flow networks, channel masks, "
                 "routing tables and outlet settings. Later lessons use supplied boundaries to keep field locations aligned.")
        st.caption("Zero marks hillslopes in the masks. Channels and land outside are missing. "
                   "The Dinf files contain proportional multiple flow, as in Start 3.")
        if st.checkbox("Prepare the download", key=f"export_{data.site}_{source}_{basin.outlet}_{cutoff}"):
            st.download_button("Download catchment", download(data.site, source, basin.outlet, cutoff),
                               file_name=f"{data.site}_Catchment_{r}_{c}.zip", mime="application/zip")
    finish("Start 4", "pages/05_S5_Tillage_Erosion.py", "Next · Start 5 · See how ploughing moves soil")


def main():
    first, second, third, fourth = lesson_header(
        "Start 4", "Draw a catchment around a stream",
        "Can moving a gauge just a few metres change the area it measures? Follow two streams to their meeting point.",
        "Catchment delineation · Montefrío and Santa Cruz", ["Read", "Move", "Test", "Decide"], "🗺️",
    )
    with first:
        read()
    with second:
        data, source, outlet = move()
    basin = trace(data.site, source, outlet)
    with third:
        test(data, basin)
    with fourth:
        decide(data, source, basin)


if __name__ == "__main__":
    main()
