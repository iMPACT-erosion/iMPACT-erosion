"""Test 1 · Choose a soil sampling design with a fixed field budget."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT, list_sites
from lesson_ui import lesson_header, predict, finish
from iMPACTools import sampling_design as sd
import soil_sampling_experiment as lab


@st.cache_data(max_entries=2, show_spinner="Reading hillslopes…")
def terrain(site):
    return sd.load(ROOT/"Case_studies"/site)


@st.cache_data(max_entries=12, show_spinner="Comparing four plans on the same hillslopes…")
def experiment(site, n, seed, bins, swaps):
    data = terrain(site)
    result = sd.compare(data, n=n, bins=bins, seed=seed, iterations=swaps)
    return result, lab.challenge(data,result)


@st.fragment
def read():
    st.subheader("Six bags, two possible plans",anchor=False)
    st.write("The dots mark soil samples. The green cells are gentle slopes. The orange cells are steep "
             "and cover one third of this imaginary field.")
    st.plotly_chart(lab.illustration(),config={"staticPlot":True})
    predict("Which plan gives steep ground its share of the six samples?",
            {"Plan A":"Count the points on orange cells. A third of six is two.",
             "Plan B":"","Both plans":"Both use six bags. Check where those bags were filled."},
            "Plan B","Two of the six points lie on steep ground. Plan A misses that terrain entirely.","t1_guess")
    st.write("In Start 11 you saw that soil can move downhill and settle. A sample from a ridge may tell "
             "you little about a hollow. In **Plan**, try to represent both steep slopes and places "
             "where flow converges without leaving a large gap between samples.")


def plan():
    st.subheader("Where would you collect the cores?",anchor=False)
    a,b = st.columns(2)
    site = a.selectbox("Orchard",list_sites("flow/stream_mask_D8.tif"),
                       format_func=lambda x: {"Montefrio":"Montefrío","SantaCruz":"Santa Cruz"}.get(x,x))
    n = b.slider("Number of samples",8,60,24,2)
    with st.expander("Repeat the draw or tune the search"):
        seed = st.slider("Draw number (random seed)",0,100,42)
        bins = st.slider("Classes per terrain variable",2,6,4)
        swaps = st.select_slider("Candidate swaps for cLHS",[500,2000,5000,10000],value=2000)
        st.caption("A new draw changes the random and grouped plans and the starting points for cLHS. "
                   "The grid stays fixed at the same budget. Tied flow counts stay together.")
    data = terrain(site)
    result, trial = experiment(site,n,seed,bins,swaps)
    method = st.radio("Place the samples",sd.METHODS,horizontal=True)
    st.write({
        "Random":"Draw each location by chance. Look for clusters and gaps.",
        "Grid":"Place samples at regular intervals. Does the grid reach the steepest ground?",
        "Stratified":"Group cells by slope and flow. Give larger groups more samples. Small groups may miss out.",
        "cLHS":"Start with the random points. Swap one point at a time to match the terrain distributions "
               "and the relationship between them. This is conditioned Latin hypercube sampling."
    }[method])
    idx = result["designs"][method]
    points = sd.field_table(data,result,method)
    distance = lab.gaps(data,idx)
    layers = {"Slope":(data.X[:,0],"slope (%)","YlOrBr"),
              "Flow":(data.X[:,1],"log(1 + upstream cells)","Blues"),
              "Distance":(distance,"m to nearest sample","YlOrRd")}
    layer = st.radio("Map background",list(layers),horizontal=True)
    st.caption(f"{data.area:.2f} ha of eligible hillslopes · {len(data.X):,} cells · mapped channels excluded. "
               "Flow counts cells draining here, including the cell itself. It is a terrain indicator, not measured moisture.")
    st.write("Click the coloured map to inspect the nearest sample, or choose its ID below. The pink ring follows your selection.")
    tag = f"t1_{site}_{n}_{seed}_{bins}_{swaps}_{method}"
    key, chart = tag+"_id", tag+"_map"
    ids = points.ID.tolist()
    focus = ids.index(st.session_state.get(key,ids[0]))
    def select():
        i = st.session_state[chart].picked
        if isinstance(i,int) and 0 <= i < len(ids):
            st.session_state[key] = ids[i]
    payload = lab.plan_layer(data,*layers[layer],points,focus)
    lab.viewer(data=payload,key=chart,on_picked_change=select)
    chosen = st.selectbox("Inspect a sample",ids,key=key)
    row = points.iloc[ids.index(chosen)]
    st.write(f"**{chosen}** · {row.slope_pct:.1f}% slope · {row.flow_cells:,.0f} contributing cells · "
             f"X {row.X:,.1f} m · Y {row.Y:,.1f} m ({data.grid['crs']})")
    steep = data.X[:,0] >= np.percentile(data.X[:,0],90)
    a,b = st.columns(2)
    a.metric("Samples on steep ground",f"{steep[idx].sum()} of {n}")
    b.metric("Largest distance to a sample",f"{distance.max():.0f} m")
    st.caption(f"Steep ground starts at the 90th percentile ({data.X[steep,0].min():.1f}% slope). "
               f"It covers {steep.mean():.1%} of eligible cells and accounts for {steep[idx].mean():.1%} of your samples.")
    return data,result,trial,method,points,tag


def test(data,result,trial,method,tag):
    st.subheader("What did your plan miss?",anchor=False)
    idx = result["designs"][method]
    st.write(f"**{data.site} · {method} · {len(idx)} samples.** Compare bars in the same interval. "
             "Where is the sample bar missing or too tall?")
    variable = st.radio("Compare distributions",["Slope (%)","Flow · log(1 + contributing cells)"],horizontal=True)
    j = int(variable.startswith("Flow"))
    st.plotly_chart(lab.distribution(data.X[:,j],idx))
    metric = ["Slope KS","Flow KS"][j]
    metrics = result["metrics"]
    best = metrics[metric].idxmin()
    st.write(f"Across all thresholds, the largest difference in cumulative shares is "
             f"**{metrics.loc[method,metric]*100:.1f} percentage points** for {method}. "
             f"The smallest gap is {metrics.loc[best,metric]*100:.1f} points ({best}).")
    with st.expander("Compare terrain coverage and follow the cLHS search"):
        st.write(f"Strata counts how many of the {len(np.unique(result['labels']))} occupied slope and flow groups "
                 "each plan visits. KS measures the largest cumulative gap on a 0–1 scale. Smaller is better. "
                 "P95 is the distance within which 95% of eligible cells have a sample. Sample r is the correlation "
                 f"between slope and log flow. The full hillslope correlation is {sd.correlation(data.X):.2f}.")
        st.dataframe(metrics.round(3))
        history = result["history"]
        fig = go.Figure()
        for i,name in enumerate(["Trial in use","Best so far"]):
            fig.add_scatter(y=history[:,i],name=name,mode="lines")
        fig.update_layout(xaxis_title="Swaps tried",yaxis_title="Mismatch",height=290,
                          legend=dict(orientation="h"),margin=dict(t=10))
        st.plotly_chart(fig)
        st.caption(f"cLHS reduced the starting mismatch from {history[0,0]:.3f} to {history[-1,1]:.3f}. "
                   "The search balances terrain frequencies and correlation. It can accept a worse move "
                   "to explore new combinations and keeps the best plan found.")
    st.subheader("Can you rebuild a hidden elevation map?",anchor=False)
    cells,errors,scores = trial
    st.write(f"Imagine you only know elevation at each plan’s sample points. Estimate the rest by giving "
             f"nearby samples more weight. All four plans face the same **{len(cells):,} cells**. "
             "Any cell sampled by any plan is excluded.")
    answer = st.radio("Which plan will have the smallest average absolute error?",sd.METHODS,
                      index=None,horizontal=True,key=tag.rsplit("_",1)[0]+"_prediction")
    if answer is None:
        st.caption("Make a prediction to reveal the results.")
        return
    winner = scores["MAE (m)"].idxmin()
    message = f"{winner} has the smallest average absolute error in this run ({scores.loc[winner,'MAE (m)']:.2f} m)."
    if np.isclose(scores.loc[answer,"MAE (m)"],scores.loc[winner,"MAE (m)"]):
        st.success("Your prediction matches the result. "+message)
    else:
        st.info(message+f" Your prediction, {answer}, gives {scores.loc[answer,'MAE (m)']:.2f} m.")
    st.dataframe(scores.sort_values("MAE (m)").round(3))
    st.caption("MAE averages absolute errors. RMSE gives larger errors more weight. "
               "Inverse distance weighting uses power 2, so twice the distance gives one quarter of the weight.")
    name = st.selectbox("Inspect elevation errors",sd.METHODS,index=sd.METHODS.index(method),key=tag+"_errors")
    values = np.full(len(data.X),np.nan)
    values[cells] = errors[name]
    limit = max(abs(e).max() for e in errors.values())
    st.plotly_chart(lab.terrain_map(data,values,"prediction − elevation (m)","RdBu_r",limit=limit))
    st.caption(f"Blue means too low and red means too high. The largest absolute error for {name} is "
               f"{abs(errors[name]).max():.2f} m. All maps use the same scale.")
    st.warning("Slope and flow come from the elevation map itself. This exercise cannot establish how "
               "accurately the same plan would map a soil property.")


def decide(data,result,trial,method,points,tag):
    st.subheader("Which plan would you take into the field?",anchor=False)
    criteria = {"Reach remote corners":"Max m","Match slope":"Slope KS","Match flow":"Flow KS"}
    priority = st.radio("Choose your priority",list(criteria),horizontal=True)
    metric = criteria[priority]
    values = result["metrics"][metric]
    leaders = values.index[np.isclose(values,values.min())].tolist()
    def units(v):
        return f"{v:.1f} m" if metric=="Max m" else f"{100*v:.1f} percentage points"
    label = {"Max m":"largest distance","Slope KS":"slope mismatch","Flow KS":"flow mismatch"}[metric]
    st.write(f"For **{data.site} · {len(points)} samples**, the smallest {label} is "
             f"**{units(values.min())}** ({', '.join(leaders)}). Your **{method}** plan gives "
             f"**{units(values[method])}**.")
    st.write("Would you move a point for easier access? Check the terrain it represents and the gap "
             "it leaves behind. Change the design in **Plan** to update the field sheet.")
    with st.expander("Check the field sheet and coordinates"):
        st.write(f"Cell centres in {data.grid['crs']} · metres. Record the actual coordinates if you move a point. "
                 "Confirm access and safe routes before visiting.")
        st.dataframe(points,hide_index=True)
    st.write(f"**{method} · {len(points)} locations.** The workbook leaves Z blank for your measurements. "
             "The archive includes every point, the four design scores, the search history and the settings.")
    if st.checkbox("Prepare my field plan",key=tag+"_export"):
        name,buf = lab.archive(data,result,method,trial[2])
        st.download_button("Download field plan and workbook",buf,file_name=name,mime="application/zip")
    st.caption("For notebook Test 2, extract the ZIP into iMPACT-Test/results. Keep completed workbooks safe "
               "before extracting another plan. Use Practice with elevation until you have measured Z. "
               "In this session, Test 2 will use your locations for an elevation exercise.")
    finish("Test 1","pages/13_T2_Spatial_Interpolation.py","Next · Test 2 · Map between samples")


def main():
    first,second,third,fourth = lesson_header(
        "Test 1","Choose where to collect soil samples",
        "You have 24 sample bags. How would you cover the orchard without missing its steepest slopes?",
        "Optimizing soil sampling",["Read","Plan","Test","Decide"],"📍")
    with first:
        read()
    with second:
        data,result,trial,method,points,tag = plan()
        st.session_state["t1_last_site"] = data.site
        st.session_state["t1_plan_"+data.site] = (
            points[["ID","X","Y","Z"]].copy(), dict(result["settings"],method=method))
    with third:
        test(data,result,trial,method,tag)
    with fourth:
        decide(data,result,trial,method,points,tag)


if __name__ == "__main__":
    main()
