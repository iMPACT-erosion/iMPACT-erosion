"""Start 2 · Read a hollow, fill it, inspect the survey and decide what to verify."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import PALETTE, ROOT, clean_plotly, list_sites
from lesson_ui import finish, lesson_header, predict
from sink_experiment import archive, grid_svg, hollow, review, section_svg, terrain


@st.cache_data(show_spinner="Finding hollows in the terrain…")
def load_site(site):
    return terrain(ROOT / "Case_studies" / site)


@st.cache_data(show_spinner=False)
def download(site):
    return archive(load_site(site))


def read():
    st.subheader("Where will water escape first?", anchor=False)
    picture, question = st.columns([1, 1.12], gap="medium")
    with picture:
        st.image(grid_svg(hollow().survey), width="stretch")
        st.caption("A view from above. Each square is a piece of land 5 metres wide.")
    with question:
        st.write("The centre is **96 m** above sea level. Imagine water rising there. "
                 "It can leave through any of the eight surrounding squares, including the corners.")
        predict("At what height can water first spill out?", {
            "96 m": "That is the bottom. Every neighbouring square is higher. Find the lowest one.",
            "100 m": "",
            "106 m": "Water only needs one way out. Look at the bottom row.",
        }, "100 m", "Yes. Water can escape through the bottom middle square. "
           "The difference between 100 m and 96 m is 4 m.", "sink_guess")
        with st.expander("Read the grid as text"):
            st.write("Top row · 106, 104, 105 m")
            st.write("Middle row · 105, 96, 103 m")
            st.write("Bottom row · 104, 100, 102 m")
    st.info("Next · Open **2 · Fill**. If the centre rises above the lowest exit, will the model lower it?")


def fill():
    st.subheader("Change the shape of the hollow", anchor=False)
    controls, view = st.columns([1, 1.45], gap="medium")
    with controls:
        floor = st.slider("Centre height (m)", 90, 104, 96)
        rim = st.slider("Bottom middle square (m)", 97, 104, 100)
        width = st.radio("Width of each square (m)", [2, 5, 10], index=1, horizontal=True)
        st.caption("Try doubling the width from 5 to 10 m. Predict whether the volume will double.")
    pit = hollow(floor, rim, width)
    with view:
        st.image(section_svg(pit), width="stretch")
        st.caption("Green shows the original ground. Blue shows the height added to the map. "
                   "The vertical scale is exaggerated.")
    a, b, c = st.columns(3)
    a.metric("Lowest exit", f"{pit.spill:g} m")
    b.metric("Height added", f"{pit.depth:g} m")
    c.metric("Volume added", f"{pit.volume:g} m³")
    if rim > pit.spill:
        st.write("The exit moved to the **bottom right corner**. Raising the middle edge further has no effect.")
    if pit.depth > 0:
        st.write(f"The model raises the centre from **{floor} to {pit.surface[1, 1]:g} m**. "
                 f"The area of one square is {width} × {width} = **{width**2} m²**. "
                 f"Multiplying by {pit.depth:g} m gives **{pit.volume:g} m³**.")
    elif floor == pit.spill:
        st.write("The centre is level with the exit. It needs no fill. The flow model must still route water across a flat surface.")
    else:
        st.write("The centre already has a downhill route. Filling leaves higher ground unchanged.")
    with st.expander("Compare the maps before and after filling"):
        for col, label, z in zip(st.columns(2), ["Survey", "After filling"], [pit.survey, pit.surface]):
            col.markdown(f"**{label}**")
            col.image(grid_svg(z), width="stretch")
    st.info("Next · Open **3 · Test**. In an orchard, do the deepest changes account for most of the volume?")


def map_figure(data, rank, mode):
    z = data.filled if mode == "After filling" else data.dem
    rows, cols = data.rows, data.cols
    fig = go.Figure(go.Heatmap(
        z=z, zmin=np.nanmin(data.dem), zmax=np.nanmax(data.dem),
        colorscale=[[0, "#83b5a2"], [.45, "#c8d7a4"], [.77, "#efdbac"], [1, "#be9468"]],
        showscale=False, hoverongaps=False,
        hovertemplate="Row %{y} · column %{x}<br>Height %{z:.2f} m<extra></extra>",
    ))
    if mode == "Corrections":
        fig.add_scatter(
            x=cols, y=rows, mode="markers", name="Raised cells",
            marker=dict(size=7, color=data.depth[rows, cols], colorscale="Blues",
                        cmin=0, cmax=np.nanmax(data.depth), line=dict(width=.6, color="#15465d")),
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            hovertemplate="Row %{y} · column %{x}<br>Raised %{marker.color:.3f} m<extra></extra>",
        )
    if len(rows):
        r, c = int(rows[rank-1]), int(cols[rank-1])
        fig.add_shape(type="circle", x0=c-4, x1=c+4, y0=r-4, y1=r+4,
                      line=dict(color="#bb330f", width=3))
    fig.update_xaxes(visible=False, range=[-6, z.shape[1]+5], constrain="domain")
    fig.update_yaxes(visible=False, range=[z.shape[0]+5, -6], scaleanchor="x", constrain="domain")
    fig.update_layout(clickmode="event+select", showlegend=False, dragmode="pan")
    fig = clean_plotly(fig, 355)
    fig.update_layout(margin=dict(l=3, r=3, t=3, b=3))
    return fig


def choose_point(map_key, rank_key, count):
    points = st.session_state[map_key]["selection"]["points"]
    if points:
        point = points[-1]
        if point.get("curve_number") == 1 and 0 <= point["point_index"] < count:
            st.session_state[rank_key] = point["point_index"] + 1


def profile(data, r, c):
    x = np.arange(max(0, c-10), min(data.dem.shape[1], c+11))
    fig = go.Figure()
    for title, z, colour, dash in [
        ("Survey", data.dem, PALETTE["deep_teal"], "solid"),
        ("Filled", data.filled, PALETTE["accent"], "dash"),
    ]:
        fig.add_scatter(x=(x-c)*data.dx, y=z[r, x], name=title, mode="lines+markers",
                        line=dict(color=colour, dash=dash), hovertemplate="%{y:.3f} m")
    fig.add_vline(x=0, line_dash="dot", line_color="#879fa0")
    fig.update_layout(xaxis_title="Distance east of selected cell (m)", yaxis_title="Elevation (m)",
                      legend=dict(orientation="h", y=1.04, yanchor="bottom"), hovermode="x unified")
    return clean_plotly(fig, 270)


def landscape(data, r, c):
    """Keep horizontal distances and elevation in metres and the same aspect ratio."""
    h, w = data.dem.shape
    fig = go.Figure(go.Surface(
        x=np.arange(w)*data.dx, y=np.arange(h-1, -1, -1)*data.dx, z=data.filled,
        surfacecolor=data.depth, colorscale=[[0, "#bcc9a4"], [.01, "#a9d9e7"], [1, "#124f86"]],
        cmin=0, cmax=np.nanmax(data.depth), colorbar=dict(title="Rise (m)", len=.65),
        hovertemplate="Height %{z:.2f} m<br>Rise %{surfacecolor:.3f} m<extra></extra>",
    ))
    fig.add_scatter3d(x=[c*data.dx], y=[(h-1-r)*data.dx], z=[data.filled[r,c]],
                      mode="markers", marker=dict(color="#bb330f", size=5), name="Selected cell")
    fig.update_layout(scene=dict(aspectmode="data", xaxis_title="East (m)", yaxis_title="North (m)",
                                 zaxis_title="Height (m)"), uirevision=data.site)
    return clean_plotly(fig, 420)


def test():
    st.subheader("Inspect the orchard", anchor=False)
    site = st.selectbox("Orchard", list_sites("topo/dem.tif"),
                        format_func=lambda s: {"Montefrio": "Montefrío", "SantaCruz": "Santa Cruz"}.get(s, s))
    data = load_site(site)
    n = len(data.rows)
    a, b, c = st.columns(3)
    a.metric("Raised cells", f"{n:,}")
    b.metric("Total fill volume", f"{data.volume:,.1f} m³")
    c.metric("Largest rise", f"{np.nanmax(data.depth):.2f} m")
    if not n:
        st.info("No cells need raising on this grid.")
        return data, None
    st.write("Choose a blue dot or change the rank below. The red ring starts on the cell "
             "with the largest correction. Several cells can belong to one hollow.")
    mode = st.radio("Map", ["Corrections", "Survey", "After filling"], horizontal=True)
    rank_key = f"sink_rank_{site}"
    plot, pick = st.columns([1.7, 1], gap="medium")
    with pick:
        rank = st.number_input("Rank by depth (1 = deepest)", 1, n, key=rank_key)
        r, c = int(data.rows[rank-1]), int(data.cols[rank-1])
        st.markdown(f"**Row {r} · column {c}**")
        st.write(f"Surveyed height **{data.dem[r,c]:.3f} m**  \n"
                 f"After filling **{data.filled[r,c]:.3f} m**")
        st.metric("Rise at this cell", f"{data.depth[r,c]:.3f} m")
        st.caption(f"One {data.dx:g} × {data.dx:g} m cell contributes "
                   f"{data.depth[r,c]*data.dx**2:.2f} m³ to the total.")
    with plot:
        key = f"sink_map_{site}_{mode}"
        st.plotly_chart(map_figure(data, rank, mode), width="stretch", key=key,
                        on_select=lambda: choose_point(key, rank_key, n), selection_mode="points",
                        config={"displayModeBar": False})
        st.caption("North is up. Green is lower and brown higher. Darker blue marks a larger rise. "
                   "Rows and columns start at zero.")
    with st.expander("Cut a profile through the selected cell"):
        st.plotly_chart(profile(data, r, c), width="stretch")
        st.caption("Zero marks the selected cell. This west–east slice may miss the lowest exit.")
    if st.checkbox("Explore the filled terrain in 3D"):
        st.caption("Drag to rotate. Blue marks raised ground and red marks your cell. "
                   "Horizontal distances start at the southwest cell centre.")
        st.plotly_chart(landscape(data, r, c), width="stretch")
    st.markdown("**Which changes would you check first?**")
    maximum = float(np.ceil(np.nanmax(data.depth)*20)/20)
    threshold = st.slider("Flag rises greater than (m)", 0., maximum,
                          min(.25, maximum), .05, key=f"review_{site}")
    count, volume = review(data, threshold)
    for label, share in [(f"{count} of {n} raised cells", count/n),
                         (f"{volume:,.1f} of {data.volume:,.1f} m³", volume/data.volume)]:
        st.progress(min(1., share), text=f"{label} · {share:.1%}")
    if count:
        st.write(f"**{count/n:.1%} of raised cells account for {volume/data.volume:.1%} of the volume.** "
                 "Changing the inspection list leaves the filled map untouched.")
        with st.expander("See the cells to inspect, deepest first"):
            rows, cols = data.rows[:count], data.cols[:count]
            st.dataframe(pd.DataFrame({"Rank": np.arange(1, count+1), "Row": rows, "Column": cols,
                                       "Rise (m)": data.depth[rows, cols].round(4)}),
                         hide_index=True, width="stretch")
            st.caption("Enter a rank above to locate that cell on the map.")
    else:
        st.info("No rise exceeds this threshold. Lower it to add cells to the inspection list.")
    st.info("Next · Open **4 · Decide**. What would you check before accepting this correction?")
    return data, (r, c)


def decide(data, point):
    st.subheader("Should the hollow stay on the map?", anchor=False)
    if point is not None:
        r, c = point
        east, north = data.grid["transform"] * (c+.5, r+.5)
        st.write(f"Your selected cell at **row {r}, column {c}** rises by **{data.depth[r,c]:.3f} m**. "
                 "Imagine the grower reports standing water here after storms.")
        st.caption(f"Cell centre · {east:,.1f} m east, {north:,.1f} m north · {data.grid['crs']}")
        predict("What would you do before modelling runoff?", {
            "Fill it because every hollow is an error.": "A real pond or terrace can store water. Check the survey against the field.",
            "Inspect the hollow and look for a drain or culvert.": "",
            "Treat the fill volume as measured runoff.": "The volume measures a change to the elevation map. We have no measured discharge here.",
        }, "Inspect the hollow and look for a drain or culvert.",
           "Yes. Check for a road crossing, a blocked drain or real water storage. "
           "A pond may need a storage model. An omitted culvert may need a mapped flow path.",
           f"sink_advice_{data.site}_{r}_{c}")
    with st.expander("How does filling work?"):
        st.write("A digital elevation model (DEM) gives the height of each cell. Priority flood starts "
                 "at open boundaries, including edges next to missing data. It works inward from the "
                 "lowest available exit, raising trapped ground just enough to connect it to an edge. "
                 "Flat areas can remain. The next lesson deals with routing.")
        if st.button("Fill the map a second time"):
            from iMPACTools import drainage_lab
            again = drainage_lab.flood(data.filled)[0]
            difference = np.nanmax(np.abs(again-data.filled))
            st.write(f"Largest change after a second pass · **{difference:.3f} m**. "
                     "A second fill should leave the surface unchanged. This tests the algorithm, "
                     "but only field evidence can tell us whether the original hollow was real.")
    with st.expander("Save the terrain for the Start 3 notebook"):
        st.write("Download the filled terrain, the depth added at every cell and a summary. "
                 "Extract the folder into iMPACT-Start/results and select it under Terrain in the "
                 "Start 3 notebook. The app can repeat this fill directly.")
        st.download_button("Download maps and summary", download(data.site),
                           file_name=f"{data.site}_Fill_Streamlit.zip", mime="application/zip")
    st.session_state["s2_orchard"] = data.site
    st.caption("In this session Start 3 will start with the same orchard and repeat this fill.")
    finish("Start 2", "pages/03_S3_Flow_Accumulation.py", "Next · Start 3 · Trace water downhill")


def main():
    first, second, third, fourth = lesson_header(
        "Start 2", "Fill hollows in a terrain map",
        "When water collects in a dip, how high must it rise to escape? "
        "Try a tiny landscape before deciding which hollows to check in an olive grove.",
        "Montefrío · Santa Cruz", ["Read", "Fill", "Test", "Decide"], "⛰️",
    )
    with first:
        read()
    with second:
        fill()
    with third:
        data, point = test()
    with fourth:
        decide(data, point)


if __name__ == "__main__":
    main()
