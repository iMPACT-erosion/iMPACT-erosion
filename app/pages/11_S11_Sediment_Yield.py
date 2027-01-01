"""Start 11 · Link water routing, tillage and field evidence."""
import numpy as np
import pandas as pd
import streamlit as st

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from iMPACTools import sediment_budget as sb
from iMPACTools.observed_erosion import load_site
import sediment_experiment as lab


@st.cache_data(max_entries=6, show_spinner="Reading the drainage network…")
def network(site, path, version):
    return sb.load(ROOT, site, path)


@st.cache_data(max_entries=2, show_spinner=False)
def samples(site):
    return {k:v for k,v in load_site(ROOT/"Case_studies"/site).tables.items() if k in ("Pu","Cs")}


def flow(gross, deposit, stored, exported):
    if gross > 0:
        st.plotly_chart(lab.build_sankey(gross, deposit, stored, exported), config={"displayModeBar":False})
    else:
        st.info("No soil detaches. Yield is zero and the delivery ratio is undefined.")


@st.fragment
def read():
    st.subheader("Follow soil down three patches", anchor=False)
    st.write("Rain and runoff detach soil. Water carries some downhill and drops the rest. "
             "The stream can store part of what arrives. The amount leaving the outlet is **sediment yield**.")
    preset = st.radio("Try a slope", list(lab.TOY_PRESETS), horizontal=True)
    supply, caps, retention, _ = lab.TOY_PRESETS[preset]
    with st.expander("Change the three patches in this example"):
        strength = st.slider("Carrying capacity multiplier", .3, 2., 1., .1)
        retention = st.slider("Channel storage in the example (%)", 0, 100, retention, 5, key="toy_"+preset)
        inputs = []
        for i, patch in enumerate(("Upper", "Middle", "Lower")):
            a,b = st.columns(2)
            inputs.append((a.number_input(patch+" supply (t/yr)",0,100,int(supply[i]),5,key=f"supply_{preset}_{i}"),
                           b.number_input(patch+" capacity (t/yr)",0,300,round(caps[i]*strength),5,
                                          key=f"cap_{preset}_{strength}_{i}")))
    df, d = lab.toy_route(*zip(*inputs), retention)
    flow(d["gross"], d["deposition"], d["storage"], d["exported"])
    st.write(f"Of **{d['gross']:.1f} t/yr** detached, **{d['delivered']:.1f}** enter the channel "
             f"and **{d['exported']:.1f}** leave the outlet.")
    with st.expander("How can a patch gain soil?"):
        st.write("Subtract deposition from local detachment. A negative balance means the patch "
                 "gains more than it loses. All amounts below are tonnes per year.")
        st.plotly_chart(lab.build_toy_bars(df))
        st.dataframe(df.round(2), hide_index=True)
    predict("If the channel stores more sediment, what changes upstream?",
            {"Less soil detaches":"Keep the rainfall and ground cover fixed.",
             "Hillslope loss stays the same":"", "More soil detaches":"Storage happens downstream."},
            "Hillslope loss stays the same",
            "In this model channel storage acts after hillslope transport. Test it in Route.", "s11_guess")
    st.caption("This small experiment is separate from the orchard controls.")


def inputs():
    options = list_sites("flow/flow_routing_D8.csv")
    site = st.selectbox("Orchard", options, index=options.index(st.session_state.get("routing_site",options[0])))
    water = st.session_state.get(f"water_maps_{site}")
    plough = st.session_state.get(f"tillage_map_{site}")
    w = {"This session · plan":1, "This session · baseline":0} if water else {}
    w["Example · R 700, C 0.20, P 1"] = None
    w.update(lab.files(site,"RUSLE",("baseline","scenario")))
    t = {"This session · practice":"trial"} if plough else {}
    t.update({"Reference · two passes":None, "No tillage":"off"})
    t.update(lab.files(site,"Tillage",("reference","scenario")))
    a,b = st.columns(2)
    choice = w[a.selectbox("Start 10 · water", list(w),key=f"water_{site}")]
    label = b.selectbox("Start 5 · tillage", list(t),key=f"practice_{site}")
    practice = t[label]
    with st.expander("How do I bring my own results here?"):
        st.write("Use the links below and return through the app in the same tab. Each lesson keeps "
                 "its latest settings per orchard until the session ends. Locally, you can also extract "
                 "the Start 5 and 10 ZIPs into iMPACT-Start/results and reopen this lesson.")
        st.page_link("pages/05_S5_Tillage_Erosion.py", label="Start 5 · Choose a practice")
        st.page_link("pages/10_S10_RUSLE_Modelling.py", label="Start 10 · Choose a cover plan")
    path = None if isinstance(choice,int) else choice
    data = network(site,path,path.stat().st_mtime_ns if path else None)
    reference = None
    if isinstance(choice,int):
        original, remaining, settings, record = water
        detail = f"{settings['strategy']} · {settings['budget']}% treated · {settings['effectiveness']}% cut in C"
        reference = lab.set_water(data, original, f"Start 10 baseline · {record}")
        data = lab.set_water(data, remaining, f"Start 10 · {detail} · {record}") if choice else reference
        st.caption("Comparing the Start 10 plan with its baseline · "+detail if choice else "Using your untreated baseline.")
    elif path and path.name=="scenario.tif" and path.with_name("baseline.tif").is_file():
        other = path.with_name("baseline.tif")
        reference = network(site,other,other.stat().st_mtime_ns)
    if practice=="trial":
        till, p = plough
        label = f"{p.depth*100:g} cm · {p.passes} passes/yr · {p.direction} · density {p.density:g} t/m³ · travel {p.travel:g} m"
        st.caption("Start 5 · "+label)
    elif practice=="off":
        till = np.where(data.inside,0.,np.nan)
    else:
        till = sb.load_tillage(data,practice)
    return data, reference, till, label


def route(data, reference, till):
    a,b = st.columns(2)
    k = a.slider("Transport capacity scale (t/yr)", 0,100,20,2)
    hold = b.slider("Share stored in the channel (%)",0,100,25,5)
    run = sb.route(data,k,hold)
    d = run.summary
    combined = np.where(data.active,run.net+till,np.nan)
    x,y,z = st.columns(3)
    x.metric("Gross loss", f"{d['gross']:,.1f} t/yr")
    y.metric("Outlet yield", f"{d['yield_t_yr']:,.1f} t/yr")
    z.metric("Delivered to outlet", f"{d['SDR']:.1%}" if d["gross"] else "Undefined")
    flow(d["gross"],d["deposition"],d["channel_storage"],d["yield_t_yr"])
    if reference is not None and reference is not data:
        if np.array_equal(data.active,reference.active):
            ref = sb.route(reference,k,hold).summary
            st.info(f"Compared with the untreated orchard at the same settings, the plan avoids "
                    f"**{ref['gross']-d['gross']:,.2f} t/yr** of gross loss. The decrease at the outlet is "
                    f"**{ref['yield_t_yr']-d['yield_t_yr']:,.2f} t/yr**. Some of the soil saved would have settled upstream.")
        else:
            st.warning("The two maps cover different areas. A direct comparison would be misleading.")
    st.write("Raise storage to 100%. Then change tillage and watch which maps respond. "
             "The plough moves soil within a closed field. Only water feeds the outlet here.")
    signed = {"Water":run.net,"Tillage":till,"Combined":combined}
    name = st.radio("Inspect a map", ["Gross loss","Deposition",*signed], index=4,horizontal=True)
    st.plotly_chart(lab.build_single_map(data,run,name,signed))
    st.caption("Red shows loss and blue shows gain on the three signed maps. Combined = gross − deposition + tillage "
               "on common hillslopes. Colours saturate near the extremes. Hover for t/ha/yr.")
    with st.expander("Check the mass balance and assumptions"):
        st.write(f"{d['gross']:,.2f} detached − {d['deposition']:,.2f} deposited − {d['channel_storage']:,.2f} "
                 f"stored − {d['yield_t_yr']:,.2f} exported = {abs(d['balance_error']):.3f} t/yr (before rounding).")
        st.write(f"The model supplies soil from {data.active.sum()*data.ha:.2f} ha. "
                 f"{(data.hills & ~data.active).sum()*data.ha:.2f} ha of hillslope without rates can pass or trap soil. "
                 "D8 sends flow to one neighbour. Capacity equals the scale × upstream area (ha)⁰·⁷ × slope / 0.10. "
                 "This annual model omits storms, gullies and interactions between tillage and runoff.")
        if d["gross"] and st.checkbox("Plot the share reaching the outlet as capacity increases"):
            ks = sorted(set([0,2,5,10,15,20,30,40,60,80,100,k]))
            ratios = [100*sb.route(data,i,hold).summary["SDR"] for i in ks]
            st.plotly_chart(lab.build_sdr_curve(ks,ratios,k,100*d["SDR"],hold))
    return run, combined, k, hold


def trace(data, run, tables):
    st.subheader("Where does sediment stop?", anchor=False)
    st.write("Choose a starting point or click a coloured hillslope. The orange line follows water to the star. "
             "Along the way other slopes add soil, so the line cannot track an individual grain.")
    ids = np.flatnonzero(data.active)
    jumps = {"Highest gross loss":int(np.nanargmax(data.gross)),
             "Most deposition":int(ids[np.argmax(run.deposition.flat[ids])]),
             "Lowest net water loss":int(ids[np.argmin(run.net.flat[ids])])}
    points = []
    for tracer, table in tables.items():
        for row in table.itertuples():
            if data.active[row.row,row.col]:
                label = f"{tracer} · {row.ID}"
                jumps[label] = int(np.ravel_multi_index((row.row,row.col),data.active.shape))
                points.append(dict(row=row.row,col=row.col,label=label))
    key = "start_path_"+data.site
    choice = st.selectbox("Start from",list(jumps),key="jump_"+data.site,
                          on_change=lambda: st.session_state.pop(key,None))
    show = st.checkbox("Mark field sites",True)
    start = st.session_state.get(key,jumps[choice])
    if not data.active.flat[start]:
        start = jumps[choice]
    pr,pc,ledger = lab.trace_d8_path(data,run,start)
    m,p = lab.build_path_figures(data,run,pr,pc,ledger,pd.DataFrame(points) if show else None)
    a,b = st.columns(2)
    def pick():
        pts = st.session_state[chart_key]["selection"]["points"]
        if pts:
            r,c = round(pts[0]["y"]),round(pts[0]["x"])
            if 0 <= r < data.active.shape[0] and 0 <= c < data.active.shape[1] and data.active[r,c]:
                st.session_state[key] = int(np.ravel_multi_index((r,c),data.active.shape))
    chart_key = "flow_path_"+data.site
    a.write("**Net water loss · t/ha/yr**")
    a.plotly_chart(m,key=chart_key,on_select=pick,selection_mode="points")
    b.write("**Supply and carrying capacity near the start**")
    b.plotly_chart(p)
    st.caption("The blue ring marks the current start. A map click overrides the preset until you choose another starting point.")
    st.info(f"From row {pr[0]}, column {pc[0]}, water takes **{len(ledger)-1} steps** to the outlet. "
            f"Deposition occurs at **{(ledger.deposit>1e-6).sum()}** steps where supply exceeds capacity.")
    with st.expander("Follow every step in tonnes per year"):
        st.caption("The profile ends at the last hillslope cell. The table continues to the outlet, where total channel storage is deducted.")
        st.dataframe(ledger.round(4),hide_index=True)


def decide(data, run, till, combined, label, k, hold, tables):
    st.subheader("Which result belongs beside a field sample?",anchor=False)
    st.write("A gauge measures what leaves the catchment. Fallout radionuclides (FRN) help estimate "
             "long-term soil redistribution at a sampled location. Compare that estimate with local net loss.")
    tracer = st.selectbox("Field tracer",list(tables))
    signs = {"Unverified":0,"Positive means loss":1,"Positive means gain":-1}
    sign = signs[st.radio("Assumption about field value Z",list(signs),horizontal=True,
                          key=f"sign_{data.site}_{tracer}")]
    view = sb.field_pairs(data,run,till,combined,tables[tracer],sign)
    if view.empty:
        st.warning("No common hillslope sites. Try another tracer or input map.")
    else:
        changes = ((view.Water*view.Combined)<0).sum()
        st.write(f"**{len(view)} of {len(tables[tracer])}** sites overlap the maps. "
                 f"Adding tillage switches **{changes}** between net loss and net gain.")
        st.plotly_chart(lab.build_frn_dumbbell(view.rename(columns={"Water":"Net loss"})))
        if sign:
            st.plotly_chart(lab.scatter(view))
            cols = st.columns(3)
            for col, model in zip(cols,("Gross","Water","Combined")):
                error = np.sqrt(np.mean((view[model]-view["Assumed FRN"])**2))
                col.metric(model+" · RMSE",f"{error:.2f} t/ha/yr")
            st.caption("Smaller root mean square error means closer agreement under this assumption. "
                       "Gross loss is shown only to illustrate the mismatch in processes.")
        st.warning("Check the tracer sign, units, sampling area and time span before validation. "
                   "Do not choose the sign by looking for the smallest error.")
        with st.expander("Inspect the paired sites"):
            st.dataframe(view.round(3),hide_index=True)
    st.write("**Advise the grower.** Would trapping sediment in the channel protect a thinning ridge? "
             "Use one site and the outlet budget to explain where you would intervene.")
    with st.expander("Save maps and field pairs for the Test 4 notebook"):
        st.write("Extract the ZIP into iMPACT-Start/results. Keep separate copies when comparing runs for the same orchard.")
        if st.checkbox("Prepare the download"):
            st.download_button("Download maps, budget and field pairs",
                               lab.package(data,run,k,hold,till,combined,label,tracer,sign,tables),
                               file_name=f"{data.site}_Sediment_Streamlit.zip",mime="application/zip")
    st.session_state["s11_last_site"] = data.site
    st.session_state["s11_budget_"+data.site] = dict(
        gross=data.gross, deposition=run.deposition, net=run.net, tillage=till, combined=combined,
        tracer=tracer, info=dict(run="Start 11 · this session", TC0_t_yr=k,
            channel_retention_pct=hold, yield_t_yr=run.summary["yield_t_yr"],
            water_source=data.source, tillage_source=label))
    st.page_link("pages/15_T4_Observed_Erosion.py",label="Use this budget in Test 4 · Examine field evidence")
    finish("Start 11","pages/12_T1_Soil_Sampling.py","Next · Test 1 · Plan your soil sampling")


def main():
    first,second,third,fourth = lesson_header(
        "Start 11","Follow soil to the outlet",
        "If you save one tonne of soil on a hillside, will one tonne less reach the outlet?",
        "Sediment yield · Water and tillage",["Read","Route","Test","Decide"],"🌊")
    with first:
        read()
    with second:
        st.subheader("How much reaches the outlet?",anchor=False)
        try:
            data, reference, till, label = inputs()
        except (OSError,ValueError,KeyError) as exc:
            st.error(f"Check the orchard and input maps or return to the examples. {exc}")
            return
        run, combined, k, hold = route(data,reference,till)
    tables = samples(data.site)
    with third:
        trace(data,run,tables)
    with fourth:
        decide(data,run,till,combined,label,k,hold,tables)


if __name__ == "__main__":
    main()
