"""Start 8 · Compare the effects of slope length, gradient and contributing area."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import lesson_factors as exchange

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from iMPACTools.topography import load_terrain, uniform_plot
from iMPACTools.dem_analysis import ls_factor
from iMPACTools.structural import quadratic_s
from topography_experiment import (factors, layer_data, package, selection_map,
                                   slopes_svg, top_cells, viewer)


@st.cache_data(max_entries=2, show_spinner="Following flow across the orchard…")
def orchard(site):
    t = load_terrain(ROOT / "Case_studies" / site)
    return t, {route: factors(t, route) for route in ("Dinf", "D8")}


def read():
    st.subheader("Which hillside would lose more per hectare?", anchor=False)
    st.write("The two plots receive the same rain and have the same soil, crop and management. "
             "On a 12% grade, the ground drops 12 m over 100 horizontal metres.")
    diagram, question = st.columns(2)
    with diagram:
        st.image(slopes_svg(), width="stretch", alt="A drops 2.4 m over 20 m. B drops 6 m over 100 m.")
        st.caption("Side views at the same scale. The dots mark the foot of each plot.")
    with question:
        predict("Which plot has the higher average LS?",
                {"A · Short and steep": "", "B · Long and gentle": "A larger total drop alone cannot tell you the loss per hectare.",
                 "They match": "The length and slope effects do not quite cancel out."},
                "A · Short and steep", "A narrowly wins. Its LS is 1.42 compared with 1.30 for B. "
                "Can you make B overtake it without making it steeper?", "s8_predict")
    st.write("**L** describes the effect of slope length. **S** describes steepness. "
             "Their product **LS** scales predicted sheet and rill erosion relative to a standard plot "
             "22.13 m long with a 9% grade. LS has no units.")
    st.caption("Next · Use Shape to change plot B while A stays fixed.")


@st.fragment
def shape():
    st.subheader("Make the gentler slope overtake A", anchor=False)
    st.write("Keep B at 6% and lengthen it until its predicted loss per hectare exceeds A’s. "
             "Then try changing the grade alone.")
    a, b = st.columns(2)
    length = a.slider("B · Horizontal length (m)", 5, 150, 100, 5)
    grade = b.slider("B · Grade (%)", 0., 35., 6., .5)
    base = uniform_plot(12., 20.)
    trial = uniform_plot(grade, length)
    left, right = st.columns(2)
    left.image(slopes_svg(length, grade), width="stretch",
               alt=f"Plot A drops 2.4 m. Plot B drops {length*grade/100:.2f} m over {length} m.")
    right.metric("Plot B · Mean LS", f"{trial[2]:.3f}", f"{trial[2]/base[2]-1:+.1%} vs A", delta_color="off")
    right.write(f"**L {trial[0]:.3f} × S {trial[1]:.3f}**. Plot A stays at LS **{base[2]:.3f}**.")
    if trial[2] > base[2] and grade == 6:
        st.success("B now has the higher LS at half the grade. Find the shortest length that still works.")
    elif grade != 6:
        st.info("Return to 6% to try the length challenge. Changing grade affects S and the way L grows.")
    else:
        st.write("A still has the higher LS. Try another 5 m on B.")
    st.caption(f"At R = 700, K = 0.03, C = 0.15 and P = 1, the predicted losses are "
               f"{3.15*base[2]:.2f} for A and {3.15*trial[2]:.2f} t/ha/yr for B.")
    st.subheader("Walk downhill in five-metre steps", anchor=False)
    n = length // 5
    cells = np.arange(1, n+1)
    local = ls_factor(grade/100, cells, 5)[2]
    fig = go.Figure(go.Bar(x=cells*5-2.5, y=local, width=4.5, marker_color="#208f83",
                           customdata=cells, hovertemplate="Cell %{customdata} · LS %{y:.3f}<extra></extra>"))
    fig.add_hline(y=trial[2], line_color="#e38136", line_dash="dash")
    fig.update_xaxes(title_text="Distance from crest (m)", range=[0, length])
    fig.update_yaxes(title_text="Local LS", rangemode="tozero")
    fig.update_layout(height=250, margin=dict(t=12,l=55,r=15,b=48))
    st.plotly_chart(fig, theme=None, config={"displayModeBar":False},
                    alt=f"First cell LS {local[0]:.3f}, last {local[-1]:.3f}. Mean {local.mean():.3f}.")
    st.write(f"The first cell has LS **{local[0]:.3f}** and the last **{local[-1]:.3f}**. "
             f"The mean of all {n} cells is **{local.mean():.3f}**, matching the orange line for plot B.")
    st.caption("Each cell receives runoff from the cells above it. In an orchard, flow can also converge from the sides.")
    with st.expander("What changes at a 9% grade?"):
        quad = quadratic_s(grade/100)
        st.write(f"At {grade:g}%, the piecewise equation gives S = **{trial[1]:.3f}** and the "
                 f"quadratic equation gives S = **{quad:.3f}**. Try 8.5%, 9% and 25%. "
                 "The piecewise equation switches at 9%. Both use the same L for each comparison.")


def test():
    st.subheader("Can a gentler cell have the higher LS?", anchor=False)
    site = st.selectbox("Orchard", list_sites(), format_func=lambda s: {"Montefrio":"Montefrío","SantaCruz":"Santa Cruz"}.get(s,s))
    t, runs = orchard(site)
    route = st.radio("Route runoff", ["Dinf","D8"], horizontal=True,
                     format_func=lambda s: "Dinf · Split flow" if s=="Dinf" else "D8 · One neighbour")
    st.caption("Both methods use the supplied D8 channel mask. Only coloured hillslope cells can be selected.")
    fields = runs[route]
    slope = np.where(t.hills, t.slope*100, np.nan)
    area = np.where(t.hills, t.counts[route]*t.ha, np.nan)
    choices = {"Combined LS":(fields["LS_factor"],"YlOrRd","LS"),
               "Grade":(slope,"YlGn","Grade (%)"),
               "Contributing area":(area,"Blues","Area (ha)"),
               "Length factor":(fields["L"],"YlOrBr","L"),
               "Steepness factor":(fields["S"],"YlGn","S"),
               "Quadratic LS":(fields["LS_quadratic"],"YlOrRd","Quadratic LS")}
    layer = st.selectbox("Map layer", list(choices))
    ids = np.flatnonzero(t.hills)
    ka, kb = f"s8_a_{site}", f"s8_b_{site}"
    def mark_extremes():
        st.session_state[ka] = int(np.nanargmax(slope))
        st.session_state[kb] = int(np.nanargmax(fields["LS_factor"]))
    if ka not in st.session_state:
        mark_extremes()
    st.button("Find steepest A and highest LS B", on_click=mark_extremes)
    target = st.radio("Click or tap to move", ["A","B"], horizontal=True, index=1)
    map_key = f"s8_view_{site}"
    def picked():
        cell = st.session_state[map_key].picked
        if isinstance(cell,int) and 0 <= cell < t.hills.size and t.hills.flat[cell]:
            st.session_state[ka if target=="A" else kb] = cell
    values, palette, units = choices[layer]
    payload = layer_data(values, palette, units, 4 if layer=="Contributing area" else 2)
    viewer(data=dict(payload, a=st.session_state[ka], b=st.session_state[kb]),
           key=map_key, on_picked_change=picked)
    st.caption("North is up. + marks the top of the colour scale. The highest 2% share the darkest colour. "
               "Switching methods keeps A and B in place. Use Find again to locate the new extremes.")
    with st.expander("Select by cell number instead"):
        st.write("Hillslope cells are numbered from west to east, one row at a time from the north.")
        for letter,key in [("A",ka),("B",kb)]:
            rank_key = key+"_rank"
            st.session_state[rank_key] = int(np.searchsorted(ids,st.session_state[key]))+1
            def change(k=key, rk=rank_key):
                st.session_state[k] = int(ids[st.session_state[rk]-1])
            st.number_input(f"Cell {letter}", min_value=1, max_value=len(ids), key=rank_key, on_change=change)
    a, b = st.session_state[ka], st.session_state[kb]
    other = "D8" if route=="Dinf" else "Dinf"
    rows = {}
    for letter, idx in [("A",a),("B",b)]:
        r,c = divmod(idx, t.hills.shape[1])
        rows[letter] = {"Row, column":f"{r}, {c}", "Grade":f"{slope.flat[idx]:.1f}%",
                        "Contributing area":f"{area.flat[idx]:.4f} ha",
                        "L":f"{fields['L'].flat[idx]:.3f}", "S":f"{fields['S'].flat[idx]:.3f}",
                        f"LS · {route}":f"{fields['LS_factor'].flat[idx]:.3f}",
                        f"LS · {other}":f"{runs[other]['LS_factor'].flat[idx]:.3f}",
                        f"Quadratic LS · {route}":f"{fields['LS_quadratic'].flat[idx]:.3f}"}
    st.table(pd.DataFrame(rows))
    ls = fields["LS_factor"]
    if a == b:
        st.info("Both markers are on one cell. Move B to compare another location.")
    elif (slope.flat[a]-slope.flat[b])*(ls.flat[a]-ls.flat[b]) < 0:
        label = "A" if slope.flat[a]<slope.flat[b] else "B"
        st.success(f"{label} is gentler but has the larger LS. Its length factor more than offsets its lower S.")
    else:
        st.write("Try a gentler location with more land draining into it. Compare the L values.")
    st.caption("The map uses the area draining through a cell, including the cell itself, "
               "and a contour width of one grid cell. A large area can reflect converging paths.")
    with st.expander("Why can a cell have such a large LS?"):
        st.write("The supplied channel boundary comes from D8. Split flow can concentrate runoff "
                 "in a different cell that still counts as a hillslope. Dividing a large contributing "
                 "area by just one cell width can then give an unusually high L. Check the same point "
                 "with both methods and inspect it for a channel before recommending treatment.")
    return site, route, t, runs


def decide(site, route, t, runs):
    st.subheader("Which hillslopes would you inspect first?", anchor=False)
    other = "D8" if route=="Dinf" else "Dinf"
    fields = runs[route]
    st.write(f"**{site} · {route}**. Start with the highest LS values using the piecewise equation. "
             "Keep the inspection area fixed and change one assumption.")
    percent = st.slider("Share of hillslopes to inspect (%)", 1, 100, 10)
    n = max(1, round(t.hills.sum()*percent/100))
    choices = {"Steepest cells":t.slope, f"LS with {other}":runs[other]["LS_factor"],
               "LS with quadratic S":fields["LS_quadratic"]}
    choice = st.radio("Compare your selection with", list(choices), horizontal=True)
    first = top_cells(fields["LS_factor"], t.hills, n)
    second = top_cells(choices[choice], t.hills, n)
    common = int((first & second).sum())
    st.metric("Shared area", f"{common/n:.1%}")
    st.write(f"Each list covers **{n*t.ha:.2f} ha**. They share **{common:,} of {n:,} cells**. "
             f"You would replace **{(n-common)*t.ha:.3f} ha** on the inspection list.")
    st.image(selection_map(first, second, t.hills), width="stretch",
             alt=f"Overlap of the two priority areas. {common} cells in common and {n-common} unique to each.")
    st.markdown(f"🟣 Both　 🔵 {route} LS only　 🟠 {choice} only")
    st.caption("Pale cells fall outside both lists. Ties follow grid order. The comparison uses the same "
               "hillslopes throughout. Rain, soil and management may change actual conservation priorities.")
    with st.expander("What if channels start farther uphill?"):
        cutoff = st.slider("Treat cells draining more than this area as channels (ha)", .05, 3., .5, .05)
        counts = t.counts[route]
        trial = t.valid & (counts*t.ha <= cutoff)
        raw = ls_factor(t.slope, counts, t.dx)[2]
        st.write(f"The supplied mask keeps **{t.hills.sum()*t.ha:.2f} ha** with mean LS "
                 f"**{raw[t.hills].mean():.2f}**. Your cutoff keeps **{trial.sum()*t.ha:.2f} ha** "
                 f"with mean LS **{raw[trial].mean():.2f}**.")
        st.caption("This separate experiment changes which cells count as hillslopes. "
                   "It leaves the selection above and the exported maps unchanged.")
    exchange.remember(site, "ls", "LS", lambda: package(site,route,t,fields))
    st.caption("Start 9 can also use the saved terrain in this session.")
    with st.expander("Save maps for the Start 9 and 10 notebooks"):
        st.write(f"Extract the ZIP into iMPACT-Start/results. Select the same {route} run in both notebooks. "
                 "The four GeoTIFFs contain L, piecewise S, their product LS_factor and LS_quadratic. "
                 "All use the supplied D8 hillslope mask. The CSV records model settings.")
        if st.checkbox("Prepare the download", key=f"s8_save_{site}_{route}"):
            name, data = package(site,route,t,fields)
            st.download_button("Download terrain factors", data, file_name=name, mime="application/zip")
    finish("Start 8", "pages/09_S9_Cover_and_Practices.py", "Next · Start 9 · Protect soil with cover and farming practices")


def main():
    first, second, third, fourth = lesson_header(
        "Start 8", "Change the length and steepness of a slope",
        "Would you protect the steepest part of an orchard first? Follow runoff downhill to see what a slope map misses.",
        "Topographic factor · Montefrío and Santa Cruz", ["Read", "Shape", "Test", "Decide"], "📐")
    with first:
        read()
    with second:
        shape()
    with third:
        run = test()
    with fourth:
        decide(*run)


if __name__ == "__main__":
    main()
