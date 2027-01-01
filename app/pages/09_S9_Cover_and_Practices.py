"""Start 9 · Time cover to storms, compare practices and map avoided soil loss."""
from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st
import lesson_factors as exchange

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from iMPACTools.catchment_maps import load_rusle_maps
from iMPACTools.management import MONTHS, PRACTICES, PRESETS, example_events
from iMPACTools.rusle_viewer import _layer
from management_experiment import (Plan, archive, months_bar, orchard_result, remaining_chart,
                                   seasonal_weights, sketch, windows)
from topography_experiment import viewer

PLOT = {"displayModeBar": False}


@st.cache_data(show_spinner="Finding storms in the Montefrío teaching record…")
def storm_calendar():
    events = example_events(ROOT)
    return len(events), *seasonal_weights(events)


@st.cache_data(max_entries=4, show_spinner="Aligning soil and terrain maps…")
def orchard(site, path, stamp):
    with exchange.paths({"ls":path}) as selected:
        return load_rusle_maps(ROOT / "Case_studies" / site, ls_path=selected["ls"])


def read():
    st.subheader("What can you change before the next storm?", anchor=False)
    left, right = st.columns(2)
    left.image(sketch(), width="stretch", alt="Rain on two slopes with ground cover and contour strips.")
    left.caption("C describes cover and management. P describes support practices that change how runoff travels.")
    with right:
        st.write("The grower can keep extra cover between olive trees for four months. "
                 "The rest of the year the soil returns to its usual condition.")
        predict("When should those four months fall?",
                {"When rain has the most erosive power": "",
                 "When the most rainy days occur": "A few intense bursts can matter more than many light showers.",
                 "Any four months will do": "Would the cover help if every erosive storm fell after it was removed?"},
                "When rain has the most erosive power",
                "Timing matters. Annual C gives more weight to months with more storm erosivity.", "s9_prediction")
    st.write("**Try a simple calculation.** If the soil loss ratio is 0.05 during cover and 0.20 otherwise, "
             "what happens when most erosive storms arrive while the cover is growing?")
    share = st.slider("Share of annual erosivity during cover (%)", 0, 100, 80, 5)
    c = (.05*share + .20*(100-share))/100
    st.write(f"Annual C = **{c:.3f}**. That gives **{1-c/.2:.1%} less loss** than C = 0.20 at the same P.")
    st.caption("This example stands alone. In Plan, choose actual months using the Start 6 teaching record.")


def preset():
    for key, value in zip(("base","canopy","ground"), PRESETS[st.session_state.s9_preset]):
        st.session_state["s9_"+key] = value


def plan_cover():
    st.subheader("Find the best four-month window", anchor=False)
    st.write("Choose a start month. The window wraps from December into January. "
             "Try to cover at least half the erosivity in four consecutive months.")
    left, right = st.columns(2)
    start = left.selectbox("First month", MONTHS, index=10)
    duration = right.slider("Months of extra cover", 0, 12, 4)
    st.selectbox("Load a starting example", list(PRESETS), key="s9_preset", on_change=preset)
    if "s9_base" not in st.session_state:
        preset()
    ground = st.slider("Ground cover during those months (%)", 0, 100, step=5, key="s9_ground")
    with st.expander("Adjust the starting soil loss ratio and canopy"):
        base = st.slider("Starting soil loss ratio", .01, 1., step=.01, key="s9_base")
        canopy = st.slider("Canopy cover during those months (%)", 0, 100, step=5, key="s9_canopy")
        st.write("The teaching model multiplies the starting ratio by (1 − 0.5 × canopy fraction) "
                 "and (1 − 0.9 × ground cover fraction) during the selected months. "
                 "The presets are illustrative assumptions.")
    count, weights, yearly = storm_calendar()
    plan = Plan(base=base, canopy=canopy, ground=ground, start=MONTHS.index(start)+1, duration=duration)
    cal = plan.calendar(weights)
    share = cal.loc[cal.protected, "weight"].sum()
    c = cal.contribution.sum()
    selected = ", ".join(MONTHS[(plan.start-1+i)%12] for i in range(duration)) or "None"
    st.plotly_chart(months_bar(cal), theme=None, config=PLOT,
                    alt=f"Selected months {selected} account for {share:.1%} of erosivity.")
    st.caption(f"Green months · {selected}. Bars show the share of total EI₃₀ across {count} retained "
               "storms in the Montefrío teaching example, 2020–2024.")
    a,b = st.columns(2)
    a.metric("Erosivity in your window", f"{share:.1%}")
    b.metric("Annual C", f"{c:.4f}", f"{(c/base-1) if not np.isclose(c,base) else 0:+.1%} loss at fixed P",
             delta_color="off")
    if duration != 4:
        st.info("Return to four months for the challenge. With all twelve selected, timing no longer matters.")
    elif share >= .5:
        st.success("Your window covers at least half the erosivity. Does it work equally well every year?")
    else:
        st.write("Try moving the window towards the tallest bars.")
    if not ground and not canopy:
        st.warning("There is no extra vegetation in this plan. Timing alone cannot change C.")
    with st.expander("Compare all start months and individual years"):
        scores = windows(weights, duration)
        best = [m for m,x in zip(MONTHS,scores) if np.isclose(x,scores.max())]
        st.write(f"Most erosivity covered over {duration} months · **{', '.join(best)}** ({scores.max():.1%}).")
        ranking = pd.DataFrame({"Start": MONTHS, "Erosivity (%)":100*scores,
                                "Annual C":[replace(plan,start=i).calendar(weights).contribution.sum()
                                            for i in range(1,13)]})
        st.dataframe(ranking.sort_values("Erosivity (%)",ascending=False).round(4), hide_index=True)
        rows = []
        for year, values in yearly.iterrows():
            shares = windows(values.to_numpy(), duration)
            winners = ", ".join(m for m,x in zip(MONTHS,shares) if np.isclose(x,shares.max()))
            rows.append([year, f"{shares[plan.start-1]:.1%}", winners, f"{shares.max():.1%}"])
        st.write("**Would you choose the same months each year?** Each row applies your recurring "
                 "calendar to one year’s storms. These are retrospective comparisons, not forecasts.")
        st.dataframe(pd.DataFrame(rows,columns=["Year","Your window","Best starts","Best share"]),hide_index=True)
    return plan, cal


def test(plan, cal):
    st.subheader("What does a support practice add?", anchor=False)
    st.write(f"Your cover plan starts in {MONTHS[plan.start-1]} and lasts {plan.duration} months. "
             "Compare it with a support practice applied throughout the year.")
    practice = st.selectbox("Support practice", list(PRACTICES), index=1)
    grade, custom = 10., .7
    if practice == "Contouring":
        grade = st.slider("Representative slope (%)", 1., 24., 10., .5)
        st.caption("Try 7%, then 18%. We interpolate the notebook’s illustrative P values and use one "
                   "representative slope throughout the orchard. The terrain map stays fixed.")
    elif practice == "Custom P":
        custom = st.slider("Fraction of loss remaining after the practice (P)", .05, 1., .7, .05)
    plan = replace(plan, practice=practice, grade=grade, custom=custom)
    c = cal.contribution.sum()
    remaining = c*plan.p/plan.base
    st.write(f"**C = {c:.4f}** · **P = {plan.p:.3f}** · **C × P = {c*plan.p:.4f}**")
    st.markdown("**How much of the original loss remains?**")
    st.plotly_chart(remaining_chart(plan,c), theme=None, config=PLOT,
                    alt=f"Cover leaves {c/plan.base:.1%}, practice {plan.p:.1%} and both {remaining:.1%}.")
    st.write(f"For every 100 tonnes originally lost, cover leaves **{100*c/plan.base:.1f} tonnes**. "
             f"The practice leaves **{plan.p:.1%} of that amount**, so together they avoid "
             f"**{100*(1-remaining):.1f} tonnes**.")
    st.caption("A lower P means more protection in this example. Check feasibility and costs locally. "
               "Avoid counting the same benefit twice if a practice also changes cover or slope length.")
    return plan


def explore(site, maps, before, after):
    layers = {"Initial": before, "Managed": after, "Avoided": before-after}
    name = st.radio("Map to inspect", list(layers), horizontal=True, index=2)
    layer = layers[name]
    limit = float(np.nanpercentile(before,98))
    data = _layer(layer, "YlGn" if name=="Avoided" else "YlOrRd", "t/ha/yr", 0, limit, 2)
    ids = np.flatnonzero(maps.valid)
    data.update(width=layer.shape[1], height=layer.shape[0],
                values={str(i):f"{layer.flat[i]:.2f}" for i in ids})
    ka, kb, key = [f"s9_{k}_{site}" for k in ("a","b","viewer")]
    if ka not in st.session_state or not maps.valid.flat[st.session_state[ka]] or not maps.valid.flat[st.session_state[kb]]:
        st.session_state[ka] = int(np.nanargmax(before))
        st.session_state[kb] = int(ids[np.argsort(before.flat[ids])[len(ids)//2]])
    target = st.radio("Click a coloured cell to move", ["A","B"], index=1, horizontal=True)
    def picked():
        cell = st.session_state[key].picked
        if isinstance(cell,int) and 0 <= cell < layer.size and maps.valid.flat[cell]:
            st.session_state[ka if target=="A" else kb] = cell
    viewer(data=dict(data,a=st.session_state[ka],b=st.session_state[kb]),key=key,on_picked_change=picked)
    st.caption("A starts at the greatest initial loss and B near the median. Maps share the initial "
               "98th percentile as the colour limit. + means higher values share the last colour.")
    with st.expander("Select cells by number"):
        for letter, cell_key in [("A",ka),("B",kb)]:
            rank = cell_key+"_rank"
            st.session_state[rank] = int(np.searchsorted(ids,st.session_state[cell_key]))+1
            def change(k=cell_key,r=rank):
                st.session_state[k] = int(ids[st.session_state[r]-1])
            st.number_input(f"Cell {letter} in grid order", min_value=1, max_value=len(ids),key=rank,on_change=change)
    rows = {}
    for letter, k in [("A",ka),("B",kb)]:
        i = st.session_state[k]
        r,col = divmod(i,layer.shape[1])
        rows[letter] = {"Row, column":f"{r}, {col}", "Soil K":f"{maps.K.flat[i]:.4f}",
                        "Terrain LS":f"{maps.LS.flat[i]:.2f}",
                        **{label:f"{x.flat[i]:.2f}" for label,x in layers.items()}}
    st.table(pd.DataFrame(rows))
    st.caption("Rates in t/ha/yr. With one C and P everywhere, every cell with positive initial loss "
               "gets the same percentage reduction. Which cell saves more tonnes per hectare?")


def decide(plan, cal):
    st.subheader("Where would the plan save the most soil?", anchor=False)
    site = st.selectbox("Orchard", list_sites("topo/LS_factor.tif"),
                        format_func=lambda x: {"Montefrio":"Montefrío","SantaCruz":"Santa Cruz"}.get(x,x))
    paths = sorted((ROOT / "iMPACT-Start" / "results").glob(site+"_LS_*/LS_factor.tif"), reverse=True)
    source = "Supplied LS map"
    path = None
    options = exchange.options(site,"ls",{p.parent.name:p for p in paths})
    if options:
        options = {source:None, **options}
        source = st.selectbox("Terrain from Start 8", list(options))
        path = options[source]
    st.caption("The model uses R = 700, the supplied soil K map and the Montefrío teaching calendar. "
               "The cover and support practice apply to all modelled hillslopes.")
    if site=="SantaCruz":
        st.info("This transfers the Montefrío storm calendar to Santa Cruz as a scenario. "
                "Local storms could favour different months.")
    maps = orchard(site, path, path.stat().st_mtime_ns if path and not isinstance(path,bytes) else None)
    source = source.removeprefix("This session · ")
    record, before, after = orchard_result(site, maps, source, plan, cal)
    initial, managed = record["initial_t_yr"], record["managed_t_yr"]
    st.write(f"**{MONTHS[plan.start-1]} · {plan.duration} months · {plan.practice}**. "
             f"Across {maps.area:.2f} ha, predicted gross soil loss goes from **{initial:,.1f}** "
             f"to **{managed:,.1f} t/yr**.")
    st.metric("Gross soil loss avoided", f"{initial-managed:,.1f} t/yr",
              f"{1-managed/initial:.1%} of initial loss", delta_color="off")
    explore(site, maps, before, after)
    st.write("Would you recommend this timing if water for the trees were scarce? Consider how long "
             "a living cover can stay in place and whether residues could protect the ground afterwards.")
    st.caption("The estimates concern sheet and rill erosion. Sediment reaching the outlet is a separate question in Start 11.")
    exchange.remember(site, "cp", "C and P", lambda: archive(maps.grid, cal, record, before, after))
    with st.expander("Save the plan for the Start 10 notebook"):
        st.write("The ZIP includes the calendar, settings and three GeoTIFFs. Extract the folder into "
                 "iMPACT-Start/results. In notebook 10, choose this C and P run with the same orchard, "
                 "R, K and LS to reproduce the managed map.")
        if st.checkbox("Prepare the download", key=f"s9_export_{site}"):
            filename, data = archive(maps.grid, cal, record, before, after)
            st.download_button("Download plan and maps", data, file_name=filename, mime="application/zip")
    finish("Start 9", "pages/10_S10_RUSLE_Modelling.py", "Next · Start 10 · Map where soil loss is greatest")


def main():
    first, second, third, fourth = lesson_header(
        "Start 9", "Choose when to protect the soil",
        "You can keep extra cover for just four months. When would you start, and how much soil could you save?",
        "Cover and support practices · C and P", ["Read", "Plan", "Test", "Decide"], "🌿")
    with first:
        read()
    with second:
        plan, cal = plan_cover()
    with third:
        plan = test(plan, cal)
    with fourth:
        decide(plan, cal)


if __name__ == "__main__":
    main()
