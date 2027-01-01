"""Test 5 · Reconstruct annual water erosion and tillage at a field site."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from field_viewer import viewer
import history_experiment as lab


@st.cache_data(max_entries=2,show_spinner="Checking rainfall and terrain…")
def inputs(site):
    folder = ROOT/"Case_studies"/site
    return (*lab.climate(folder),lab.load_rusle_maps(folder))


@st.cache_data(max_entries=4,show_spinner="Routing sediment for each retained year…")
def route(site,table,capacity,storage):
    maps = inputs(site)[3]
    result = dict(settings=dict(site=site),table=table)
    return lab.evolution.route_years(ROOT,site,result,maps.K*maps.LS,capacity,storage)


@st.cache_data(max_entries=2,show_spinner=False)
def tracers(site):
    return lab.evolution.tracer_locations(ROOT/"Case_studies"/site,inputs(site)[3].valid)


@st.fragment
def read():
    st.subheader("Same rain, different timing",anchor=False)
    st.write("Give two imaginary years 600 mm of rain each. Spread it evenly in the first year. "
             "Choose how many months receive all the rain in the second.")
    n = st.slider("Rainy months in year B",1,12,3)
    fig = go.Figure()
    for label,months,colour in [("A · even",12,"#4c86b8"),("B · your year",n,"#dd8538")]:
        fig.add_bar(x=list(range(1,13)),y=[600/months]*months+[0]*(12-months),
                    marker_color=colour,name=label)
    fig.update_layout(height=235,margin=dict(t=6,b=5,l=6,r=6),legend=dict(orientation="h"),
                      xaxis=dict(dtick=1,title="Month"),yaxis_title="Rain (mm)")
    st.plotly_chart(fig)
    st.write(f"The Modified Fournier Index (MFI) is **50 mm** in A and **{600/n:.1f} mm** in B. "
             "Square each monthly depth, add the squares and divide by the annual total.")
    predict("If the same 600 mm fall in three months instead of twelve, how does MFI change?",
            {"It stays the same":"The total stays the same. Squaring gives wetter months more influence.",
             "It doubles":"Compare 200 mm with 50 mm.","It quadruples":""},
            "It quadruples","A higher index suggests more concentrated rainfall. Monthly totals cannot tell "
            "us the intensity of individual storms.","t5_guess")
    st.caption("This example is separate from the rainfall record used in Build.")


def build():
    sites = list_sites("topo/LS_factor.tif")
    previous = st.session_state.get("t4_last_site",sites[0])
    site = st.selectbox("Orchard",sites,index=sites.index(previous),
                        format_func=lambda s: {"Montefrio":"Montefrío","SantaCruz":"Santa Cruz"}.get(s,s))
    saved = st.session_state.get("t4_analysis_"+site)
    meta = saved["settings"] if saved else {}
    if saved:
        st.info(f"Test 4 · {meta['source']} · ID {meta['selected_ID']} · {meta['Z_hypothesis']}. "
                "Follow this location in Test. You can compare the historical mean with your earlier budget.")
    else:
        st.caption("You can start with the supplied field sites or bring a selection from Test 4 in this tab.")
    st.page_link("pages/15_T4_Observed_Erosion.py",label="Test 4 · Choose an observation")
    monthly,annual,ref,maps = inputs(site)
    lo,hi = int(annual.index.min()),int(annual.index.max())
    first,last = st.slider("Calendar years",lo,hi,(lo,hi),key="period_"+site)
    coverage = st.slider("Minimum original rainfall coverage (%)",0,100,90,5)
    with st.expander("Which records can we use?"):
        st.write("A year needs all twelve monthly estimates and enough original readings. "
                 + ("Missing daily values use the supplied gap-filled record." if site=="Montefrio" else
                    "The Córdoba records use 15 and 10 minute intervals. Monthly totals are scaled by observed coverage."))
        st.write(f"Annual erosivity is a proxy. We multiply 700 by annual MFI divided by **{ref:.1f} mm**, "
                 "the mean across complete years with at least 90% observed readings. "
                 "This reference stays fixed when you filter the record.")
        st.dataframe(annual[["coverage","complete","rain_mm","MFI","R_proxy"]].round(3))
    st.subheader("What if cover improved earlier?",anchor=False)
    st.write("Compare unchanged cover with a change at the beginning of a year. Both histories receive "
             "the same rainfall. Choose the year after the period to leave management unchanged.")
    change = st.slider("First year with new cover",first,last+1,(first+last)//2,key=f"cover_{site}_{first}_{last}")
    a,b = st.columns(2)
    initial = a.slider("Starting C",.05,.80,.20,.05)
    after = b.slider("C after the change",0.,.80,.10,.01)
    table = lab.cover(annual,maps,first,last,coverage,change,initial,after)
    if table.empty:
        st.warning("No years pass both checks. Widen the period or lower the coverage threshold.")
        st.stop()
    missing = sorted(set(range(first,last+1))-set(table.index))
    st.caption(f"{len(table)} of {last-first+1} years retained. Excluded years · "
               +(", ".join(map(str,missing)) or "none")+". Totals cover retained years only. Loss in missing years is unknown.")
    year = st.selectbox("Inspect a retained year",table.index.tolist(),index=int(table.scenario.argmax()))
    view = st.radio("Gross loss per hectare",["Annual","Cumulative"],horizontal=True)
    values = table[["baseline","scenario"]]
    st.plotly_chart(lab.chart(values if view=="Annual" else values.cumsum(),
                    {"baseline":"Unchanged cover","scenario":"Your scenario"},
                    "t/ha/yr" if view=="Annual" else "t/ha",year,first,last,view=="Annual"))
    st.caption(f"The dotted line marks {year} · rain {table.loc[year,'rain_mm']:.1f} mm · "
               f"proxy R {table.loc[year,'R_proxy']:.1f} · C {table.loc[year,'C']:.2f}. "
               "The curves use the supplied K and LS maps with P = 1.")
    a,b = st.columns(2)
    a.metric("Scenario total",f"{table.scenario.sum():,.1f} t/ha")
    b.metric("Gross loss avoided",f"{table.avoided.sum():+,.1f} t/ha")
    st.write(f"The wettest retained year was **{table.rain_mm.idxmax()}**. The highest MFI occurred in "
             f"**{table.MFI.idxmax()}**. "+(f"Gross loss peaked in **{table.scenario.idxmax()}**."
             if table.scenario.max()>0 else "The scenario has no gross loss."))
    carry = saved is not None and st.toggle("Keep the transport capacity and channel storage from Test 4",True)
    capacity,storage = (float(meta["TC0_t_yr"]),float(meta["channel_retention_pct"])) if carry else (20.,25.)
    st.caption(f"Annual D8 routing · capacity scale {capacity:g} t/yr · channel storage {storage:g}%. "
               "The annual sources are rebuilt from rainfall and cover, independently of any static Start 11 treatment.")
    series = route(site,table,capacity,storage)
    with st.expander("Check the annual sediment balance"):
        st.write("Gross detachment equals hillslope deposition plus channel storage plus outlet yield. "
                 "These are whole-catchment amounts in tonnes per year. Tillage stays within the field.")
        st.dataframe(series.audit[["gross","deposition","channel_storage","yield_t_yr","balance_error"]].round(3))
    cfg = dict(site=site,first=first,last=last,min_coverage_pct=coverage,change_year=change,
               cut_pct=100*(1-after/initial),selected_year=year,used_years=len(table))
    return series,cfg,dict(initial_C=initial,after_C=after,TC0_t_yr=capacity,channel_retention_pct=storage),saved


def field_sites(series,saved):
    active = series.network.active
    points = tracers(series.network.site)
    choices = {}
    if saved:
        meta = saved["settings"]
        df = saved["points"]
        selected = df.loc[df.ID.astype(str)==meta["selected_ID"]].iloc[0]
        if active[selected.row,selected.col]:
            choices[f"Test 4 · {meta['source']} · {selected.ID}"] = (int(selected.row),int(selected.col))
        else:
            st.warning("The Test 4 site is outside the historical hillslope grid. Choose another location. "
                       "No field value is transferred to a neighbouring cell.")
        if meta["source"]=="Tree mounds":
            extra = df.loc[active[df.row,df.col],["ID","row","col","Z"]].copy()
            points = pd.concat([points,extra.assign(source="Tree mounds")],ignore_index=True)
    for p in points.itertuples():
        choices[f"{p.source} · {p.ID}"] = (p.row,p.col)
    unit = np.where(active,series.per_pass,np.nan)
    for label,i in [("Greatest tillage loss",np.nanargmax(unit)),("Greatest tillage gain",np.nanargmin(unit))]:
        choices[label] = tuple(np.unravel_index(i,active.shape))
    return choices,points


def test(series,cfg,params,saved):
    site,year = cfg["site"],cfg["selected_year"]
    st.subheader("What changed on this slope?",anchor=False)
    st.write("Change the number of passes separately from cover. Try stopping cultivation on a ridge, "
             "then inspect a hollow. The same change can reduce both soil removal and soil accumulation.")
    a,b = st.columns(2)
    old = a.slider("Passes per year before",0,6,2)
    new = b.slider("Passes per year after",0,6,0)
    start = st.slider("First year of new tillage",cfg["first"],cfg["last"]+1,(cfg["first"]+cfg["last"])//2,
                      key=f"t5_pass_{site}_{cfg['first']}_{cfg['last']}")
    st.caption("Start 5 reference per pass · 15 cm deep, 1.5 t/m³, 1 m travel factor, both axes. "
               "The dates are hypothetical. The terrain stays fixed and each year routes water independently.")
    means,mass,unit = lab.schedule(series,old,new,start)
    choices,points = field_sites(series,saved)
    active = series.network.active
    tag = f"t5_{site}_{next(iter(choices))}"
    key,chart,jump = tag+"_cell",tag+"_map",tag+"_jump"
    def select():
        st.session_state[key] = int(np.ravel_multi_index(choices[st.session_state[jump]],active.shape))
    choice = st.selectbox("Jump to a location",list(choices),key=jump,on_change=select)
    if key not in st.session_state:
        select()
    if st.button("Return to the selected location"):
        select()
    index = st.session_state[key]
    rc = tuple(map(int,np.unravel_index(index,active.shape)))
    component = st.radio("Net soil loss",["Combined","Water","Tillage"],horizontal=True).lower()
    view = st.radio("Map period",["Annual mean","Inspected year","Cumulative"],horizontal=True)
    layer = means[component]
    if view=="Inspected year":
        water = series.water[series.table.index.get_loc(year)]
        till = mass.loc[year,"passes"]*unit
        layer = dict(water=water,tillage=till,combined=water+till)[component]
    elif view=="Cumulative":
        layer = layer*len(mass)
    units = "t/ha" if view=="Cumulative" else "t/ha/yr"
    def pick():
        i = st.session_state[chart].picked
        if isinstance(i,int) and 0<=i<active.size and active.flat[i]:
            st.session_state[key] = i
    st.write("Click a coloured cell to move the pink ring. Red means loss and blue means gain. "
             "Dots show eligible field locations. Each layer has its own colour range.")
    viewer(data=lab.inspector(layer,index,points,units),key=chart,on_picked_change=pick)
    ids = np.flatnonzero(active)
    rank = tag+"_number"
    st.session_state[rank] = int(np.searchsorted(ids,index))+1
    def move():
        st.session_state[key] = int(ids[st.session_state[rank]-1])
    st.number_input("Hillslope cell in row order",1,len(ids),key=rank,on_change=move)
    at = points.loc[(points.row==rc[0]) & (points.col==rc[1])]
    label = choice if rc==choices[choice] else "Selected cell"
    if len(at):
        label = ", ".join(f"{p.source} · {p.ID}" for p in at.itertuples())
    st.write(f"**{label}** · row {rc[0]}, column {rc[1]} · {component} "
             f"({year if view=='Inspected year' else view}) **{layer[rc]:+.2f} {units}**.")
    local = lab.local_series(series,mass,unit,rc,old)
    st.plotly_chart(lab.chart(local,dict(water="Water",tillage="Tillage",combined="Combined"),
                              "Net loss (t/ha/yr)",year,cfg["first"],cfg["last"]))
    st.caption(f"In {year} · water {local.loc[year,'water']:+.2f} plus tillage "
               f"{local.loc[year,'tillage']:+.2f} gives {local.loc[year,'combined']:+.2f} t/ha/yr.")
    with st.expander("Compare cumulative redistribution with unchanged tillage"):
        cumulative = local[["combined","unchanged_passes"]].cumsum()
        st.plotly_chart(lab.chart(cumulative,dict(unchanged_passes="Keep old passes",combined="Your schedule"),
                                  "Net loss (t/ha)",year,cfg["first"],cfg["last"]))
        st.caption("Both curves use your cover scenario. Negative totals mean net accumulation.")
    params.update(passes_before=old,passes_after=new,tillage_change=start,location=label,row=rc[0],col=rc[1])
    return means,mass,local,at


def decide(series,cfg,params,saved,means,mass,local,at):
    site = cfg["site"]
    st.subheader("Can one year represent the field record?",anchor=False)
    st.write(f"**{site} · {params['location']}** · {len(local)} retained years. "
             "Rates below combine water and tillage in t/ha/yr.")
    a,b,c = st.columns(3)
    a.metric(str(cfg["selected_year"]),f"{local.loc[cfg['selected_year'],'combined']:+.2f}")
    b.metric("Annual mean",f"{local.combined.mean():+.2f}")
    c.metric("Cumulative (t/ha)",f"{local.combined.sum():+.2f}")
    delta = local.avoided_net_loss.sum()
    st.write(f"Keeping the original pass count minus your tillage schedule gives **{delta:+.2f} t/ha**. "
             "A positive difference means less net loss under your schedule. A negative difference "
             "can also mean less soil arriving from upslope.")
    if at.empty:
        st.info("There is no field estimate at this cell. Choose a field ID in Test to compare evidence.")
    for p in at.itertuples():
        st.write(f"**{p.source} · {p.ID}** · recorded Z **{p.Z:.2f}**.")
        if p.source=="Tree mounds":
            st.caption("Tree mound evidence stays descriptive. Its reference differs from the tracer records.")
            continue
        if saved and saved["settings"]["source"]==p.source:
            pairs = saved["pairs"]
            match = pairs.loc[(pairs.ID==p.ID)&(pairs.row==p.row)&(pairs.col==p.col)]
            if len(match):
                row = match.iloc[0]
                st.write(f"Test 4 estimated **{row.Combined:+.2f} t/ha/yr** with a single set of conditions. "
                         f"Your reconstruction averages **{local.combined.mean():+.2f} t/ha/yr**. "
                         "The two runs can differ in inputs as well as timing.")
                if "Assumed_FRN" in match:
                    st.write(f"Under the Test 4 hypothesis **{saved['settings']['Z_hypothesis']}**, "
                             f"the assumed field rate is **{row.Assumed_FRN:+.2f} t/ha/yr**.")
                else:
                    st.caption("The sign is unverified. Keep the original value separate from modelled loss.")
    st.warning("Check the tracer period, sign, units and sampling area before judging agreement. "
               "Missing years and a hypothetical management history limit what you can infer.")
    st.write("Which date would you verify with the grower first? Explain how it could change your result.")
    pairs = lab.averages(tracers(site),means)
    st.session_state["t5_last_site"] = site
    st.session_state["t5_analysis_"+site] = dict(
        settings={**cfg, **params}, years=local.index.tolist(), pairs=pairs.copy())
    if saved:
        params.update(field_source=saved["settings"]["source"],field_ID=saved["settings"]["selected_ID"],
                      Z_hypothesis=saved["settings"]["Z_hypothesis"],start11=saved["settings"]["start11"])
    with st.expander("Save annual maps and field estimates for Test 6"):
        st.write("Extract the ZIP into iMPACT-Test/results for notebook Test 6. The export includes all eligible "
                 "Pu and Cs sites, annual budgets and the rainfall audit. Keep different runs in separate folders.")
        if st.checkbox("Prepare the download"):
            monthly,annual,ref,maps = inputs(site)
            name,buf = lab.archive(series,maps,monthly,annual,ref,cfg,params,local,mass,means,pairs)
            st.download_button("Download history and maps",buf,file_name=name,mime="application/zip")
    finish("Test 5","pages/17_T6_Model_Performance.py","Next · Test 6 · Evaluate model performance")


def main():
    first,second,third,fourth = lesson_header(
        "Test 5","Reconstruct soil erosion history",
        "What if the grower had changed cover or stopped ploughing ten years earlier?",
        "Rainfall, cover and tillage",["Read","Build","Test","Decide"],"📅")
    with first:
        read()
    with second:
        st.subheader("Which years can you reconstruct?",anchor=False)
        series,cfg,params,saved = build()
    with third:
        trial = test(series,cfg,params,saved)
    with fourth:
        decide(series,cfg,params,saved,*trial)


if __name__ == "__main__":
    main()
