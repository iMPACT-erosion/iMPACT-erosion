"""Test 7 · What changes when the inputs and the equations are uncertain?"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from field_viewer import viewer
import monte_carlo_experiment as lab


@st.fragment
def read():
    st.subheader("How often would you send a field team?", anchor=False)
    st.write("Imagine ten possible net losses at one site. Each dot is a simulation in t/ha/yr. "
             "Below zero the soil accumulates. The dashed line marks the visit threshold.")
    values = np.array([-6,-3,0,2,4,7,10,12,16,24])
    limit = st.slider("Visit above (t/ha/yr)",0,25,10)
    hits = values > limit
    fig = go.Figure()
    for flag,name,color,symbol in [(False,"At or below","#159681","circle"),(True,"Above","#df8732","diamond")]:
        x = values[hits==flag]
        fig.add_scatter(x=x,y=np.ones(len(x)),mode="markers",name=name,
                        marker=dict(color=color,size=12,symbol=symbol),hovertemplate="%{x} t/ha/yr<extra></extra>")
    fig.add_vline(x=limit,line_dash="dash",line_color="#999")
    fig.update_layout(height=155,yaxis_visible=False,xaxis_range=[-8,27],legend_orientation="h",
                      margin=dict(l=12,r=12,t=4,b=4))
    st.plotly_chart(fig)
    st.write(f"**{hits.sum()} out of 10** exceed {limit} t/ha/yr · **{hits.mean():.0%}**. "
             "A draw exactly on the line does not count.")
    predict("With the same assumptions, what does running more draws improve?",
            {"The precision of the estimated fraction":"",
             "The accuracy of the soil measurements":"The field measurements stay fixed.",
             "The choice of equations":"Every draw still uses the same set of equations."},
            "The precision of the estimated fraction","More draws reduce sampling noise. The soil processes can still be uncertain.",
            "t7_predict")
    st.caption("This example is separate from the orchard. In Draw, start with the whole slope. "
               "In Test, follow sediment to one location.")


def shares(parts):
    if not parts.sum():
        st.info("All predictions coincide. There is no spread to divide.")
        return
    a,b,c = st.columns(3)
    for col,name,v in zip((a,b,c),["Equations","Parameters","Interaction"],parts/parts.sum()):
        col.metric(name,f"{v:.1%}")
    st.caption("Shares of variance. Interaction measures how differently equations respond to the same input changes.")


def draw():
    st.subheader("Would perfect inputs settle the question?",anchor=False)
    ss = st.session_state
    sites = list_sites("topo/LS_factor.tif")
    previous = next((ss[k] for k in ("t6_last_site","t5_last_site","t4_last_site","routing_site")
                     if ss.get(k) in sites),sites[0])
    site = st.selectbox("Orchard",sites,index=sites.index(previous))
    saved = ss.get("t6_analysis_"+site)
    options = {p.name:p for p in (ROOT/"iMPACT-Start"/"results").glob(site+"_Ensemble_*")
               if (p/"settings.csv").exists()}
    folder = None
    if options:
        folder = options.get(st.selectbox("Start 10 maps",["Rebuild reference",*options]))
    try:
        ctx = lab.context(site,folder)
    except (ValueError,OSError,KeyError) as exc:
        st.error(f"Check the Start 10 ensemble or rebuild the reference. {exc}")
        st.stop()
    data = ctx.data
    st.write(f"**{data.meta['ensemble']}** · {data.meta['area_ha']:.2f} ha. Two alternatives each for rainfall, "
             "soil and slope give eight maps of gross loss before deposition or tillage.")
    st.caption(f"{data.meta['scenario']} · {data.meta['record']} · {data.meta['years']}")
    st.caption("Each draw applies the same relative changes to all eight maps. "
               "One simulation represents a possible long-term rate, not an individual year.")
    a,b = st.columns(2)
    n = a.select_slider("Draws per water equation",[500,1000,2000,5000],value=2000)
    seed = b.number_input("Random seed for both experiments",0,9999,42)
    dist = st.radio("How to sample each range",["Uniform","Triangular"],horizontal=True)
    st.caption("Uniform gives equal weight across the range. Triangular favours the reference value.")
    mode = st.radio("Uncertain inputs",["All factors","Only cover","Fixed inputs"],horizontal=True)
    defaults = [20,15,10,50,20]
    widths = {}
    with st.expander("Change the input ranges",expanded=mode!="Fixed inputs"):
        for j,(key,label) in enumerate(zip(["R","K_scale","LS_scale","C","P"],
                ["Rainfall erosivity","Soil erodibility","Slope length and steepness","Cover","Support practices"])):
            active = mode=="All factors" or (mode=="Only cover" and key=="C")
            widths[key] = st.slider(label+(" (−%)" if key=="P" else " (±%)"),0,80,defaults[j],5,
                                    key="t7_"+key) if active else 0
        st.caption("Independent inputs. C cannot exceed 1. P can only decrease from its reference.")
    threshold = st.slider("Gross mean loss above (t/ha/yr)",0,300,70,5)
    cfg = dict(n=n,seed=seed,distribution=dist,threshold=threshold,model="M1",**widths)
    sim = lab.joint.simulate(data,**cfg)
    lo,mid,hi = np.percentile(sim.y,[5,50,95])
    st.write(f"**{(sim.y>threshold).mean():.1%}** of the simulated orchard means exceed {threshold} t/ha/yr. "
             f"Median **{mid:.1f}** · middle 90% **{lo:.1f} to {hi:.1f} t/ha/yr**.")
    s = sim.summary
    fig = go.Figure(go.Scatter(x=s["median"],y=s.index,mode="markers",marker=dict(color="#159681",size=9),
        error_x=dict(type="data",symmetric=False,array=s.p95-s["median"],arrayminus=s["median"]-s.p05),
        hovertemplate="%{y} · median %{x:.2f}<extra></extra>"))
    fig.add_vline(x=threshold,line_dash="dash",line_color="#999")
    fig.update_layout(height=300,margin=dict(t=8,b=8,l=8,r=8),yaxis_autorange="reversed",
                      xaxis_title="Gross mean loss (t/ha/yr)")
    st.plotly_chart(fig)
    st.caption("Each dot is a median. Lines span the middle 90% within one formulation. Try Fixed inputs.")
    shares(sim.parts)
    with st.expander("Identify the equations and check the Start 10 plan"):
        st.dataframe(s.round(3))
        avoided = data.avoided[:,None]*sim.draws.ratio.to_numpy()
        st.write(f"Reducing C by {data.meta['cut_C_pct']:g}% on the same {data.meta['treated_ha']:.2f} ha "
                 f"avoids a median **{np.median(avoided):.1f} t/yr** of gross loss. "
                 "The local experiment uses untreated maps.")
    return site,folder,ctx,saved,cfg,sim


def location(ctx, risk, site, meta):
    mask = ctx.data.mask
    cells = np.flatnonzero(mask)
    choices = dict(ctx.points)
    wanted = f"{meta.get('source')} · ID {meta.get('focus_ID',meta.get('selected_ID'))}"
    if meta and wanted not in choices:
        st.info("The previous point is outside the shared tracer set. Select another site.")
    start = choices.get(wanted,0)
    if wanted not in choices:
        start = ctx.points[0][1]
    tag = f"t7_{site}_{wanted}_{ctx.data.meta['ensemble']}"
    sel,chart,jump = tag+"_cell",tag+"_map",tag+"_location"
    def select():
        st.session_state[sel] = choices[st.session_state[jump]]
    names = list(choices)
    st.selectbox("Jump to a location",names,index=names.index(wanted) if wanted in names else 0,
                 key=jump,on_change=select)
    if st.button("Return to the chosen location") or sel not in st.session_state:
        st.session_state[sel] = choices.get(st.session_state[jump],start)
    idx = st.session_state[sel]
    layers = {"Above threshold":"exceedance","Soil gain":"deposition","Model disagreement":"disagreement"}
    layer = layers[st.radio("Map of net redistribution",list(layers),horizontal=True)]
    units = "percentage points" if layer=="disagreement" else "%"
    def pick():
        cell = st.session_state[chart].picked
        if isinstance(cell,int) and 0<=cell<mask.size and mask.flat[cell]:
            st.session_state[sel] = int(np.searchsorted(cells,cell))
    st.write("Click a coloured cell to move the pink ring. Dots mark tracer samples. "
             "Disagreement is the gap between the highest and lowest exceedance percentages.")
    viewer(data=lab.payload(ctx,risk[layer],idx,units,[i for _,i in ctx.points[3:]]),
           key=chart,on_picked_change=pick)
    labels = [name for name,i in ctx.points if i==idx]
    label = " / ".join(labels) or "Selected cell"
    st.caption(f"{label} · {risk[layer][idx]:.1f} {units}")
    return idx,label


def test(site,folder,ctx,saved,seed):
    st.subheader("Can the same patch lose soil or gain it?",anchor=False)
    ss = st.session_state
    meta = (saved or ss.get("t4_analysis_"+site,{})).get("settings",{})
    history = ss.get("t5_analysis_"+site,{}).get("settings",{})
    limit = meta.get("threshold")
    if saved:
        st.info(f"Test 6 · {meta['source']} · {meta['focus_ID']} · {meta['hypothesis']}. "
                + ("The starting threshold comes from your visit plan." if limit is not None else
                   "The starting threshold is an example. Field units and sign remain unverified."))
    st.page_link("pages/17_T6_Model_Performance.py",label="Review your field comparison in Test 6")
    st.write("Here we route eight untreated water maps and add either linear or quadratic tillage. "
             "This separate experiment uses uniform ranges and the seed from Draw. "
             "The other Draw controls only affect gross loss.")
    a,b = st.columns(2)
    n = a.select_slider("Draws per combination",[64,128,256],value=64)
    passes = b.slider("Tillage passes per year",0,6,2)
    if history:
        st.caption(f"Try your Test 5 schedules · {history['passes_before']} passes before "
                   f"{history['tillage_change']} and {history['passes_after']} afterwards. "
                   "This simulation keeps one pass count throughout.")
    water = a.slider("Water input ranges (%)",0,100,100,10)
    till = b.slider("Tillage input ranges (%)",0,100,100,10)
    with st.expander("What varies at 100%?"):
        st.write("R ±20%, K ±15%, LS ±10%, C ±50% (capped at 1), P up to 20% lower. "
                 "Transport capacity scale 10–30 t/yr. Channel storage stays at 25%. "
                 "Depth 10–20 cm, density 1.35–1.65 t/m³ and travel factor 0.6–1.4 m. "
                 "At 0% the corresponding inputs are fixed. The equations still differ.")
    threshold = st.slider("Local net loss above (t/ha/yr)",0.,max(200.,float(limit or 0)),
                          float(limit if limit is not None else 20),.5)
    cfg = dict(n=n,seed=seed,water_pct=water,tillage_pct=till,passes=passes)
    sim = lab.simulation(site,folder,cfg)
    risk = lab.risks(site,folder,cfg,threshold)
    idx,label = location(ctx,risk,site,meta)
    result = lab.inspect(ctx,sim,risk,idx,label,threshold)
    s = result["summary"].loc["Combined"]
    st.write(f"Net loss · median **{s.Median:+.1f}** · middle 90% **{s.P05:+.1f} to {s.P95:+.1f} t/ha/yr**. "
             f"**{s['Gain %']:.1f}%** of predictions show soil gain.")
    y = result["local"]["Combined"]
    rates = (y>threshold).mean(axis=1).reshape(8,2)*100
    fig = go.Figure()
    for j,law in enumerate(lab.process.LAWS):
        fig.add_bar(x=lab.joint.MODELS,y=rates[:,j],name=law,marker_color=["#159681","#df8732"][j],
                    hovertemplate="%{x} · %{y:.1f}%<extra>"+law+"</extra>")
    fig.update_layout(height=280,yaxis_title="Above threshold (%)",yaxis_range=[0,105],
                      legend_orientation="h",margin=dict(t=8,b=8,l=8,r=8))
    st.plotly_chart(fig)
    st.write(f"Across 16 combinations, **{rates.min():.1f}% to {rates.max():.1f}%** exceed "
             f"{threshold:g} t/ha/yr. Try zero passes. The two bars in each pair should agree.")
    shares(s[["Structure","Parameters","Interaction"]].to_numpy())
    with st.expander("Compare the processes and outlet yield"):
        st.dataframe(result["summary"].round(3))
        st.caption("Rates in t/ha/yr. The last three columns are variances in squared units.")
        low,med,high = np.percentile(sim.outlet,[5,50,95])
        st.write(f"Water delivers a median **{med:.1f} t/yr** to the outlet "
                 f"(middle 90% · {low:.1f} to {high:.1f}). Tillage moves soil within the terrain.")
    return result


def decide(ctx,saved,gross,result):
    st.subheader("Would you visit this location?",anchor=False)
    rec = result["record"]
    y = result["local"]["Combined"]
    hits = y > rec["threshold"]
    se = 100*hits.mean(axis=0).std(ddof=1)/np.sqrt(rec["n"])
    st.write(f"**{rec['location']}** · row {rec['row']}, column {rec['col']}. "
             f"**{hits.sum():,} of {hits.size:,}** predictions exceed {rec['threshold']:g} t/ha/yr "
             f"(**{hits.mean():.1%}**).")
    st.caption(f"Monte Carlo standard error · {se:.2f} percentage points. "
               f"The 16 combinations share {rec['n']} draws. Each combination gets equal weight.")
    if saved:
        points = saved["points"]
        matched = points.loc[(points.row==rec["row"]) & (points.col==rec["col"])]
        for p in matched.itertuples():
            st.write(f"**Test 6 · {saved['settings']['source']} · {p.ID}** · single conditions "
                     f"**{p.Combined:+.1f}** · historical mean **{p.combined_mean:+.1f} t/ha/yr**.")
            if hasattr(p,"assumed_FRN"):
                st.write(f"Assumed field rate **{p.assumed_FRN:+.1f} t/ha/yr** "
                         f"under the hypothesis **{saved['settings']['hypothesis']}**.")
            else:
                st.caption(f"Recorded Z · {p.Z:.2f}. Sign unverified. No numerical field error is calculated.")
        if matched.empty:
            st.caption("No matched Test 6 observation at this cell. Return to your field ID in Test.")
    st.warning("These fractions describe the chosen scenarios. They are not measured frequencies or a validated "
               "forecast. The tracer period, rainfall record and management assumptions can differ.")
    st.write("Would your decision survive a different tillage law? Change the seed, then increase the draws. "
             "Which differences persist and which shrink?")
    with st.expander("Save both experiments for the notebooks"):
        st.write("Extract the two folders into iMPACT-Test/results. JointMC contains the gross simulations. "
                 "ProcessMC contains the local draws, variance components and three maps. Keep runs separate.")
        if st.checkbox("Prepare ZIP"):
            st.download_button("Download Monte Carlo results",lab.archive(ctx,gross,result),
                               file_name=ctx.data.meta["site"]+"_MonteCarlo.zip",mime="application/zip")
    finish("Test 7","pages/19_T8_Global_Sensitivity.py","Next · Test 8 · Global sensitivity analysis")


def main():
    first,second,third,fourth = lesson_header(
        "Test 7","Monte Carlo simulations","How often would the same hillside cross your field visit threshold?",
        "Uncertain inputs and equations",["Read","Draw","Test","Decide"],"🎲")
    with first:
        read()
    with second:
        site,folder,ctx,saved,gross,sim = draw()
    with third:
        result = test(site,folder,ctx,saved,gross["seed"])
        from sensitivity_experiment import snapshot
        st.session_state["t7_analysis_"+site] = snapshot(ctx,gross,sim,result)
        st.session_state["t7_last_site"] = site
    with fourth:
        decide(ctx,saved,gross,result)


if __name__ == "__main__":
    main()
