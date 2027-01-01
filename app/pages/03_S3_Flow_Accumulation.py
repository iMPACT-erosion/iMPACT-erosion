"""Start 3 · Follow contributing area from six squares to an orchard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT, clean_plotly, list_sites
from lesson_ui import finish, lesson_header, predict
from flow_experiment import channels, count_svg, export_flow, load_terrain, paths_svg, routes

METHODS = ["Single path (D8)", "Multiple paths"]
COLOURS = ["#eef2ed", "#b9521e", "#147d73", "#273b77"]
LABELS = ["Neither", "D8 only", "Multiple only", "Both"]


@st.cache_data(show_spinner="Following downhill paths across the orchard…", max_entries=4)
def orchard(site, survey):
    return load_terrain(ROOT / "Case_studies" / site, survey)


@st.cache_data(show_spinner="Packaging both drainage networks…", max_entries=2)
def download(site, survey, cutoff):
    return export_flow(orchard(site, survey), cutoff)


def read():
    st.subheader("How much land drains through F?", anchor=False)
    picture, question = st.columns([1.2, 1], gap="medium")
    with question:
        st.write("Imagine a raindrop on each of six equal squares. Every drop follows the arrows. "
                 "Count the square where each drop started, including F itself.")
        correct = predict("How many squares contribute to F?", {
            "3 squares": "Three arrows enter F. Follow them backwards to find the squares farther uphill.",
            "5 squares": "You found all the upstream squares. Add the rain that falls directly on F.",
            "6 squares": "",
        }, "6 squares", "Yes. B and E each pass on two contributions. C sends one and F adds its own.", "flow_guess")
    with picture:
        st.image(count_svg(correct is True), width="stretch")
        st.caption("Numbers show accumulated counts." if correct else "Each square contributes one unit. Arrows point downhill.")
        with st.expander("Read the paths as text"):
            st.write("A flows through B to F. D flows through E to F. C flows straight to F.")
    st.write("This count is called **flow accumulation**. With 5 × 5 m squares, each contribution "
             "represents 25 m² of land. The count tells us about drainage area. Rainfall and infiltration "
             "would be needed to estimate actual runoff.")
    st.info("Next · Open **2 · Route**. What happens when there is more than one way downhill?")


def route():
    st.subheader("Which way is steepest?", anchor=False)
    st.write("From one square, the ground drops 1 m to the east and 0.4 m to the south. "
             "The diagonal route to the south-east is longer. How far must it drop to win?")
    drop = st.slider("Drop to the south-east (m)", 0., 3., 1.2, .1)
    trial = routes(drop)
    for col, method, values in zip(st.columns(2), METHODS, (trial.single, trial.split)):
        col.markdown(f"**{method}**")
        col.image(paths_svg(values), width="stretch")
    winner = "east" if trial.single[0] else "south-east"
    st.write(f"D8 sends everything **{winner}**. The east slope is **20%** and the diagonal slope is "
             f"**{trial.grades[1]:.1%}**. Multiple flow shares the contribution among downhill neighbours "
             "in proportion to their slopes.")
    st.caption("Thicker arrows carry a larger share. Dashed routes receive zero. Displayed percentages are rounded.")
    with st.expander("Check the arithmetic"):
        st.write("Slope is vertical drop divided by horizontal travel distance. A diagonal across a "
                 "5 m square measures about 7.07 m. Compare a drop of 1.4 m with 1.5 m.")
        st.dataframe(pd.DataFrame({"Direction": ["East", "South-east", "South"], "Drop (m)": trial.drops,
                                   "Distance (m)": trial.distances, "Slope (%)": 100*trial.grades,
                                   "Share (%)": 100*trial.split}).round(2),
                     hide_index=True, width="stretch")
        st.write(f"All three shares together account for **{trial.split.sum():.0%}** of the starting contribution.")
    st.info("Next · Open **3 · Test**. Will the two rules give the same answer at every point?")


def fit_map(fig, shape, r, c):
    h, w = shape
    fig.add_shape(type="circle", x0=c-4, x1=c+4, y0=r-4, y1=r+4,
                  line=dict(color="#e13a21", width=3))
    fig.update_xaxes(visible=False, range=[-6,w+5], constrain="domain")
    fig.update_yaxes(visible=False, range=[h+5,-6], scaleanchor="x", constrain="domain")
    fig.update_layout(showlegend=False, clickmode="event+select", dragmode="pan")
    fig = clean_plotly(fig, 400)
    fig.update_layout(margin=dict(l=3, r=3, t=3, b=3))
    return fig


def accumulation_map(data, method, r, c):
    area = data.d8 if method == METHODS[0] else data.multi
    cell = data.dx**2/10000
    high = max(np.nanmax(data.d8), np.nanmax(data.multi))
    fig = go.Figure(go.Heatmap(
        z=np.log10(area/cell), zmin=0, zmax=np.log10(high/cell), hoverinfo="skip",
        colorscale=[[0, "#f2f5e9"], [.24, "#a9d8cd"], [.52, "#348ea0"], [1, "#102f66"]],
        showscale=False,
    ))
    # A scatter layer makes every valid grid cell selectable on the raster.
    y, x = np.where(np.isfinite(area))
    fig.add_scattergl(x=x, y=y, mode="markers", marker=dict(size=4, color="rgba(0,0,0,0.001)"),
                      selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0)),
                      customdata=area[y,x], hovertemplate="Row %{y} · column %{x}<br>%{customdata:.4f} ha<extra></extra>")
    return fit_map(fig, area.shape, r, c)


def select_location(prefix, row, column):
    st.session_state[prefix+"_r"] = int(row)
    st.session_state[prefix+"_c"] = int(column)


def pick_cell(chart, prefix):
    points = st.session_state[chart]["selection"]["points"]
    if points and points[-1].get("curve_number") == 1:
        select_location(prefix, points[-1]["y"], points[-1]["x"])


def test():
    st.subheader("Follow one point across both maps", anchor=False)
    a, b = st.columns(2)
    sites = list_sites("topo/dem_fill.tif")
    previous = st.session_state.get("s2_orchard")
    site = a.selectbox("Orchard", sites, index=sites.index(previous) if previous in sites else 0,
                       format_func=lambda s: {"Montefrio": "Montefrío", "SantaCruz": "Santa Cruz"}.get(s, s))
    source = b.selectbox("Terrain", ["Supplied surface", "Repeat the Start 2 fill"],
                         index=int(previous==site),key="s3_terrain_"+site)
    survey = source != "Supplied surface"
    data = orchard(site, survey)
    st.caption(f"Each square is {data.dx:g} m wide. Filling raised {data.raised:,} cells on this input. "
               "The Start 2 option rebuilds the surface from the original survey.")
    method = st.radio("Routing rule", METHODS, horizontal=True)
    st.write("Click the map or enter a row and column. The red ring starts at the largest D8 area. "
             "Switch rules to compare the same point. Darker blue means more land drains through it.")
    prefix = f"flow_{site}_{int(survey)}"
    rr, cc = np.unravel_index(np.nanargmax(data.d8), data.d8.shape)
    split_only = (data.d8 <= .5) & (data.multi > .5)
    if split_only.any():
        example = np.unravel_index(np.argmax(np.where(split_only, data.multi-data.d8, -np.inf)),
                                   data.d8.shape)
        st.button("Find a branch that only appears with splitting at 0.50 ha",
                  on_click=select_location, args=(prefix, *example))
    plot, pick = st.columns([1.85, 1], gap="medium")
    with pick:
        h, w = data.d8.shape
        st.session_state.setdefault(prefix+"_r", int(rr))
        st.session_state.setdefault(prefix+"_c", int(cc))
        r = st.number_input("Row", 0, h-1, key=prefix+"_r")
        c = st.number_input("Column", 0, w-1, key=prefix+"_c")
        st.metric("Single path", f"{data.d8[r,c]:.4f} ha")
        st.metric("Multiple paths", f"{data.multi[r,c]:.4f} ha")
    with plot:
        key = prefix+"_map"
        st.plotly_chart(accumulation_map(data, method, r, c), key=key, width="stretch",
                        on_select=lambda: pick_cell(key, prefix), selection_mode="points",
                        config={"displayModeBar": False})
        st.caption("North is up. Both maps use the same logarithmic colour scale to reveal small tributaries.")
    st.write(f"At this point D8 counts **{data.flow.d8[r,c]:,.0f} squares**. "
             f"With splitting, the equivalent is **{data.flow.multi[r,c]:,.2f} squares**. "
             "A fraction of a square can contribute along each path.")
    with st.expander("Does any contributing area disappear?"):
        outlets = data.flow.direction == 0
        st.write(f"The grid covers **{data.total:.3f} ha**. Add the areas at all **{outlets.sum()} exits**. "
                 "Summing every cell along a path would count upstream land repeatedly.")
        for label, area in zip(METHODS, [data.d8, data.multi]):
            st.write(f"**{label}** · largest area {np.nanmax(area):.3f} ha · "
                     f"all exits together {area[outlets].sum():.3f} ha")
        st.caption("On a flat without a lower neighbour, the model follows a route recorded while filling the terrain.")
    if st.checkbox("Explore the drainage paths in 3D"):
        area = data.d8 if method == METHODS[0] else data.multi
        fig = go.Figure(go.Surface(z=data.flow.z, x=np.arange(w)*data.dx,
                                   y=np.arange(h-1,-1,-1)*data.dx, surfacecolor=np.log10(area),
                                   cmin=np.log10(data.dx**2/10000),
                                   cmax=np.log10(max(np.nanmax(data.d8), np.nanmax(data.multi))),
                                   colorscale="Blues", showscale=False, hoverinfo="skip"))
        fig.add_scatter3d(x=[c*data.dx], y=[(h-1-r)*data.dx], z=[data.flow.z[r,c]],
                          mode="markers", marker=dict(size=5, color="#e13a21"), name="Your cell")
        fig.update_layout(scene=dict(aspectmode="data", xaxis_title="East (m)", yaxis_title="North (m)",
                                     zaxis_title="Height (m)"), uirevision=prefix)
        st.plotly_chart(clean_plotly(fig, 420), width="stretch")
    st.info("Next · Open **4 · Decide**. Would both rules mark your point as a channel?")
    return data, survey, r, c


def decide(data, survey, r, c):
    st.subheader("Where would you look for a channel?", anchor=False)
    st.write("A square becomes a possible channel when its contributing area exceeds a chosen limit. "
             "Start at half a hectare, then halve the limit. Which smaller branches appear?")
    cutoff = st.slider("Area threshold (ha)", .05, 3., .50, .05)
    st.session_state["s3_flow"] = dict(site=data.site, row=int(r), col=int(c), cutoff=cutoff,
                                       source="Repeat the Start 2 fill" if survey else "Supplied surface")
    st.caption("Start 4 can reuse this terrain, selected cell and channel threshold in this session.")
    classes = channels(data, cutoff)
    counts = [int((classes == i).sum()) for i in range(4)]
    for col, label, count in zip(st.columns(3), LABELS[1:], counts[1:]):
        col.metric(label, f"{count:,} cells")
    colours = [[edge, colour] for i, colour in enumerate(COLOURS) for edge in (i/4, (i+1)/4)]
    fig = go.Figure(go.Heatmap(
        z=classes, zmin=-.5, zmax=3.5, colorscale=colours, showscale=False, hoverongaps=False,
        text=np.array(LABELS)[np.nan_to_num(classes).astype(int)],
        hovertemplate="Row %{y} · column %{x}<br>%{text}<extra></extra>",
    ))
    st.markdown("**:orange[Orange]** · D8 only　 **:green[Teal]** · Multiple only　 **:blue[Dark blue]** · Both")
    st.plotly_chart(fit_map(fig, classes.shape, r, c), width="stretch",
                    config={"displayModeBar": False})
    st.write(f"**{LABELS[int(classes[r,c])]}** at your red ring · row {r}, column {c}. "
             f"Single path **{data.d8[r,c]:.4f} ha** · multiple paths **{data.multi[r,c]:.4f} ha**.")
    for label, n in zip(METHODS, (counts[1]+counts[3], counts[2]+counts[3])):
        st.progress(n/len(data.flow.order), text=f"{label} · {n:,} cells · {n/len(data.flow.order):.1%} of the grid")
    st.caption("The threshold changes the channel map. The contributing areas stay the same.")
    predict("The two maps disagree on a branch. What would help you check it?", {
        "Lower the limit until both maps show it.": "Changing a rule can create agreement without new evidence.",
        "Check aerial images and inspect the ground after rain.": "",
        "Assume the darker line carries more litres per second.": "The map measures area. Rainfall and infiltration also influence discharge.",
    }, "Check aerial images and inspect the ground after rain.",
       "Yes. Look for a defined bed, scour or sediment deposits. Compare them with both predictions.",
       "flow_advice")
    with st.expander("Save both networks for the Start 4 notebook"):
        st.write("The ZIP includes terrain, slope, D8 direction, both accumulation maps, masks and routing tables. "
                 "Extract the folder into iMPACT-Start/results and select it under Terrain in notebook 4. "
                 "Start 4 also accepts these settings directly in this session.")
        st.caption("Mask values are zero for hillslopes. Channel cells are marked as missing. "
                   "The files labelled Dinf use proportional multiple flow across all downhill neighbours, "
                   "which can include more than two directions.")
        if st.checkbox("Prepare the download", key=f"prepare_{data.site}_{survey}_{cutoff}"):
            st.download_button("Download maps and tables", download(data.site, survey, cutoff),
                               file_name=f"{data.site}_Flow_Streamlit.zip", mime="application/zip")
    finish("Start 3", "pages/04_S4_Catchment_Delineation.py", "Next · Start 4 · Draw a catchment around a stream")


def main():
    first, second, third, fourth = lesson_header(
        "Start 3", "Trace water downhill",
        "Where might a stream begin? Follow rain from six squares of land to the drainage paths of an olive grove.",
        "Flow accumulation · Montefrío and Santa Cruz", ["Read", "Route", "Test", "Decide"], "🌊",
    )
    with first:
        read()
    with second:
        route()
    with third:
        data, survey, r, c = test()
    with fourth:
        decide(data, survey, r, c)


if __name__ == "__main__":
    main()
