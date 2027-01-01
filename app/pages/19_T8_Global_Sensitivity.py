"""Test 8 · Which measurements would help the grower?"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lesson_ui import finish, lesson_header, predict
from ui import list_sites
import sensitivity_experiment as lab

NAMES = {"R":"Rainfall erosivity","K":"Soil erodibility","LS":"Slope length and steepness",
         "C":"Cover","P":"Support practices","TC₀":"Transport capacity","Depth":"Tillage depth",
         "Density":"Bulk density","Travel":"Travel distance","Dummy":"Dummy"}


@st.fragment
def read():
    st.subheader("What changes when you know the cover?", anchor=False)
    st.write("In this small example, soil loss depends on rain and cover. "
             "A random sample label has no effect. Compare all 400 draws with just one quarter of them.")
    rng = np.random.default_rng(42)
    rain,cover,label = rng.random((3,400))
    loss = 100*(.8+.4*rain)*(.5+cover)
    choice = st.radio("Group by",["Cover factor C","Rainfall","Random label"],horizontal=True)
    group = st.select_slider("Inspect one quarter",["Lowest","Lower middle","Upper middle","Highest"])
    x = {"Cover factor C":cover,"Rainfall":rain,"Random label":label}[choice]
    part = np.array_split(x.argsort(),4)[["Lowest","Lower middle","Upper middle","Highest"].index(group)]
    grid = np.sort(loss)
    fig = go.Figure()
    curves = []
    for name,y,color,dash in [("All draws",loss,"#159681","solid"),("Selected quarter",loss[part],"#df8732","dash")]:
        pct = 100*np.searchsorted(np.sort(y),grid,side="right")/len(y)
        curves.append(pct)
        fig.add_scatter(x=grid,y=pct,mode="lines",name=name,
                        line=dict(color=color,dash=dash,shape="hv"),hovertemplate="%{y:.1f}% at or below %{x:.1f}")
    gap = abs(curves[0]-curves[1])
    i = gap.argmax()
    fig.add_scatter(x=[grid[i]]*2,y=[v[i] for v in curves],mode="lines+markers",
                    name="Largest gap",line=dict(color="#db5684",width=3))
    fig.update_layout(height=290,legend_orientation="h",margin=dict(t=8,b=8,l=8,r=8),
                      xaxis_title="Gross loss (t/ha/yr)",yaxis_title="At or below (%)")
    st.plotly_chart(fig)
    st.write(f"At **{grid[i]:.1f} t/ha/yr**, the curves differ by **{gap[i]:.1f} percentage points**. "
             f"The largest gap on a 0–1 scale is **{gap[i]/100:.3f}**.")
    st.caption("This illustrates one Kolmogorov–Smirnov (KS) distance. SAFE PAWN compares many groups, "
               "takes the median distance and repeats the calculation with resampling.")
    predict("Why can even the random label produce a gap?",
            {"Chance changes which draws enter each group":"",
             "The label drives erosion":"The label never enters the loss calculation."},
            "Chance changes which draws enter each group","SAFE uses a dummy input to show how large sampling noise can be.",
            "t8_guess")


def chart(run, output, model):
    frame = run.scores
    rows = frame.loc[(frame.output==output)&(frame.model==model)].set_index("factor")
    rows = rows.dropna(subset=["PAWN"])
    if rows.empty:
        st.info("No ranking for this response. The inputs are fixed or every draw gives the same answer. "
                "For a threshold, try a limit near the median.")
        return None
    d = rows.loc["Dummy"]
    ordered = rows.drop(index="Dummy").sort_values("PAWN",ascending=False)
    top = ordered.iloc[0]
    name = ordered.index[0]
    st.write(f"**{model}** · highest median score · **{NAMES[name]} {top.PAWN:.3f}**. "
             f"Dummy range **{d.p05:.3f}–{d.p95:.3f}**.")
    fig = go.Figure()
    fig.add_vrect(x0=d.p05,x1=d.p95,fillcolor="#999",opacity=.18,line_width=0)
    fig.add_trace(go.Scatter(x=rows.PAWN,y=rows.index,mode="markers",
        marker=dict(size=10,color=["#df8732" if k=="Dummy" else "#159681" for k in rows.index]),
        error_x=dict(type="data",symmetric=False,array=rows.p95-rows.PAWN,
                     arrayminus=rows.PAWN-rows.p05,color="#8196ad"),
        hovertemplate="%{y} · %{x:.3f}<extra></extra>"))
    fig.update_layout(height=125+29*len(rows),margin=dict(t=8,b=8,l=10,r=10),
                      yaxis_autorange="reversed",xaxis_range=[-.02,1.02],xaxis_title="PAWN score")
    st.plotly_chart(fig)
    st.caption("Dots show medians. Lines show the middle 90% of SAFE resamples. "
               "The shaded band is the dummy range. Scores measure distribution shifts, not shares of variance.")
    if top.p05<=d.p95:
        st.warning("The leading input does not clear the dummy range. Repeat with more draws before prioritising it.")
    elif len(ordered)>1 and top.p05<=ordered.p95.iloc[1:].max():
        st.info("The leader clears the dummy range but overlaps another input. The order may change.")
    else:
        st.write("The leading range clears the dummy and the other inputs in this experiment.")
    return name


def matrix(values):
    z = values.to_numpy()
    fig = go.Figure(go.Heatmap(z=z,x=values.columns,y=values.index,zmin=0,zmax=1,
        colorscale="Blues",showscale=False,xgap=1,ygap=1,hoverongaps=False,
        hovertemplate="%{y} · %{x} · %{z:.3f}<extra></extra>"))
    fig.update_layout(height=115+26*len(values),yaxis_autorange="reversed",xaxis_side="top",
                      margin=dict(t=12,l=5,b=5,r=5),xaxis_tickangle=-55)
    st.plotly_chart(fig)
    st.caption("Darker blue indicates a larger distribution shift on a common 0–1 scale. "
               "Blank cells indicate fixed inputs or constant outputs. Hover or open the table for exact scores.")
    with st.expander("Read the scores as a table"):
        st.dataframe(values.round(3))


def orchard():
    st.subheader("Which input would you measure first?",anchor=False)
    sites = list_sites("topo/LS_factor.tif")
    site = st.selectbox("Orchard",sites,index=sites.index(st.session_state.get("t7_last_site",sites[0])))
    saved = st.session_state.get("t7_analysis_"+site)
    st.page_link("pages/18_T7_Monte_Carlo.py",label="Change the draws or map location in Test 7")
    if saved:
        st.success("Using your two Test 7 experiments from this session. Changes here leave those draws intact.")
    else:
        st.info("Using a rebuilt Test 7 example. Continue from Test 7 in this tab to analyse your own location.")
    gross,local = saved or lab.example(site)
    meta = gross.meta
    st.write(f"**{meta['scenario']}** · {len(gross.x):,} {meta['distribution'].lower()} draws per formulation "
             f"· seed {meta['seed']}. Gross loss is the mean over the modelled hillslopes.")
    st.caption("R represents rainfall, K soil, LS terrain, C cover and P support practices. "
               "All eight formulations receive the same relative input changes.")
    a,b = st.columns(2)
    sizes = sorted({v for v in [250,500,1000,2000,len(gross.x)] if v<=len(gross.x)})
    n = a.select_slider("Use the first draws",sizes,value=min(1000,len(gross.x)))
    bins = b.select_slider("Orchard groups",[4,6,8,10],value=8)
    shrink = a.slider("Keep this much of the C range (%)",0,100,100,10)
    threshold = b.slider("Gross loss threshold (t/ha/yr)",0,300,int(meta["threshold"]))
    st.caption("At 0%, cover is fixed at its reference. Only this orchard experiment changes. "
               "Try reducing the range, then compare the leader with the original.")
    kind = st.radio("Orchard response",["Mean loss","Above threshold"],horizontal=True)
    model = st.selectbox("Water formulation",lab.mc.joint.MODELS)
    run = lab.gross_run(**vars(gross),n=n,groups=bins,threshold=threshold,shrink=shrink,repeats=30)
    key = "Mean" if kind=="Mean loss" else "Above"
    chart(run,key,model)
    m = run.table.loc[model]
    st.write(f"**{model}** averages **{m.sample_mean:.1f} t/ha/yr**. "
             f"**{m.exceed_pct:.1f}%** exceed the threshold.")
    with st.expander("Compare eight water equations"):
        matrix(lab.area.matrix(run,key))
        st.write("Multiplying all losses by a positive constant preserves the order of the draws. "
                 "The mean-loss sensitivities can therefore match even when the predicted amounts differ. "
                 "A common threshold can separate them.")
        st.dataframe(run.table.round(3))
    return run,local


def field(data):
    st.subheader("Does the answer change at one location?",anchor=False)
    m = data.meta
    st.write(f"**{m['site']} · {m['location']}** · row {m['row']}, column {m['col']} · "
             f"{m['n']} shared draws · {m['passes']} passes per year.")
    st.caption(f"Original Test 7 local experiment · water ranges {m['water_pct']}% · tillage ranges "
               f"{m['tillage_pct']}% · seed {m['seed']}. TC₀ controls water transport. "
               "Depth, density and travel determine the amount moved by tillage.")
    output = st.radio("Local or outlet response",lab.cell.OUTPUTS,horizontal=True)
    threshold = st.number_input("Local net loss threshold (t/ha/yr)",min_value=0.,value=float(m["threshold"]),
                                step=.5,disabled=output!="Above threshold")
    a,b = st.columns(2)
    bins = a.radio("Local groups",[4,8],horizontal=True)
    repeats = b.radio("SAFE resamples",[30,100],horizontal=True)
    st.caption(f"About {len(data.x)//bins} draws per group. With small groups even the dummy can score highly.")
    run = lab.local_run(**vars(data),groups=bins,threshold=threshold,repeats=repeats)
    model = a.selectbox("Water map",lab.mc.joint.MODELS)
    law = b.selectbox("Tillage law",lab.mc.process.LAWS)
    pair = [model+"_"+v for v in lab.mc.process.LAWS]
    if output=="Outlet yield":
        st.write("The two tillage laws share the same outlet series. Only water routes sediment to the outlet. "
                 "Any tillage score here reflects sampling noise.")
        outlet = data.outlet[lab.mc.joint.MODELS.index(model)]
        st.write(f"Median outlet yield · **{np.median(outlet):.1f} t/yr**.")
    else:
        left,right = run.table.loc[pair].itertuples()
        st.write(f"Linear and quadratic tillage give median net losses of **{left.median_net:+.1f}** "
                 f"and **{right.median_net:+.1f} t/ha/yr**. The shares above {threshold:g} t/ha/yr "
                 f"are **{left.above_pct:.1f}%** and **{right.above_pct:.1f}%**.")
    if not m["passes"]:
        st.info("With zero passes, neither tillage law moves soil. Compare both rows for the same water map.")
    key = model+"_"+law
    chart(run,output,key)
    st.write("**Compare all 16 combinations**")
    matrix(lab.cell.matrix(run,output))
    with st.expander("Check the pairs and the resampling ranges"):
        st.dataframe(run.table.round(3))
        st.dataframe(run.scores.loc[(run.scores.output==output)&run.scores.model.isin(pair)].round(3),
                     hide_index=True)
    return run,output,key


def decide(gross,run,output,key):
    st.subheader("One field day. What would you measure?",anchor=False)
    st.write(f"**{run.settings['location']} · {output}** · compare the same response across formulations.")
    rows = run.scores.loc[run.scores.output==output]
    # Tillage is downstream of the outlet calculation, so count each outlet series only once.
    count = 8 if output=="Outlet yield" else 16
    models = lab.cell.MODELS[::2] if count==8 else lab.cell.MODELS
    votes = []
    ranked = 0
    for model in models:
        block = rows.loc[rows.model==model].set_index("factor").dropna()
        if block.empty:
            continue
        ranked += 1
        physical = block.drop(index="Dummy")
        first = physical.PAWN.idxmax()
        if physical.loc[first,"p05"] > block.drop(index=first).p95.max():
            votes.append(first)
    st.write(f"**{ranked} of {count}** responses vary enough to rank. "
             f"**{len(votes)}** have one input whose lower bound exceeds every other upper bound, including the dummy.")
    if votes:
        for name in dict.fromkeys(votes):
            st.write(f"**{NAMES[name]}** leads clearly in **{votes.count(name)} of {count}**.")
    else:
        st.info("There is no clear single priority under this rule. Inspect the ranges before spending the field budget.")
    st.caption("This is a conservative screening rule, not a significance test. Equations share draws, "
               "so these counts do not represent independent votes.")
    if ranked:
        st.write(f"**Stability check · {key}**")
        st.caption("Compare the full design with its first half and a second SAFE resampling seed. "
                   "To change the Monte Carlo draws themselves, change the seed in Test 7.")
        data = run.data
        i = lab.cell.MODELS.index(key)
        y = data.outlet[i//2] if count==8 else data.y[i]
        if output=="Above threshold":
            y = (y>run.settings["analysis_threshold"]).astype(float)
        if np.ptp(y):
            x = data.x.to_numpy(float)
            seed = run.settings["seed"]
            checks = rows.loc[rows.model==key].set_index("factor")[["PAWN"]].rename(columns={"PAWN":"Full"})
            for label,n,s in [("First half",len(x)//2,seed),("New SAFE seed",len(x),seed+1)]:
                active = np.ptp(x[:n],axis=0)>0
                checks[label] = np.nan
                if active.any() and np.ptp(y[:n]):
                    names = [name for name,keep in zip(lab.cell.FACTORS,active) if keep]
                    vals = lab.scores(x[:n,active],y[:n],run.settings["groups"],
                                      run.settings["resamples"],s,names)
                    checks[label] = vals.PAWN
            st.dataframe(checks.round(3))
        else:
            st.info("The selected combination has a constant response. Choose another pair or change the threshold.")
    st.write("Name one measurement worth improving and one assumption you would check first. "
             "Would your recommendation change if the grower cared about downstream sediment instead?")
    with st.expander("Save both SAFE analyses"):
        st.write("Download the paired draws, equations, settings and PAWN scores for both experiments. "
                 "The orchard export includes the narrowed cover range if you changed it.")
        if st.checkbox("Prepare ZIP"):
            st.download_button("Download sensitivity results",lab.archive(gross,run),
                               file_name=run.settings["site"]+"_SAFE_PAWN.zip",mime="application/zip")
    finish("Test 8","pages/20_T9_Calibration.py","Next · Test 9 · Model calibration")


def main():
    first,second,third,fourth = lesson_header(
        "Test 8","Global sensitivity analysis","Which measurement would reduce uncertainty where it matters?",
        "SAFE Toolbox · PAWN",["Read","Rank","Test","Decide"],"⚖️")
    with first:
        read()
    with second:
        gross,data = orchard()
    with third:
        run,output,key = field(data)
        site = run.settings["site"]
        st.session_state["t8_last_site"] = site
        st.session_state["t8_analysis_"+site] = dict(
            settings=run.settings.copy(), output=output, model=key,
            scores=run.scores.loc[(run.scores.output==output)&(run.scores.model==key)].copy(),
            gross=gross.scores.copy(), shrink=gross.settings["C_range_retained_pct"])
    with fourth:
        decide(gross,run,output,key)


if __name__ == "__main__":
    main()
