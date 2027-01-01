"""Test 9 · Fit western sites and reserve the east for validation."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from observations_experiment import scatter
import calibration_experiment as lab


@st.fragment
def read():
    st.subheader("Can two different covers explain the same loss?",anchor=False)
    st.write("Two rainfall equations give different estimates for one hillside. "
             "Adjust the second cover factor C to match the first prediction.")
    c = st.slider("Cover factor for the wetter estimate",0.,.40,.20,.01)
    values = [100*.20,200*c]
    fig = go.Figure(go.Bar(y=["100 × 0.20",f"200 × {c:.2f}"],x=values,orientation="h",
                           marker_color=["#159681","#df8732"],text=values,textposition="outside"))
    fig.update_layout(height=190,yaxis_autorange="reversed",xaxis_range=[0,90],
                      margin=dict(l=5,r=5,t=10,b=5),xaxis_title="Gross loss (t/ha/yr)")
    st.plotly_chart(fig)
    st.write(f"The predictions differ by **{abs(values[0]-values[1]):.1f} t/ha/yr**. "
             "The example holds soil, slope and support practices fixed.")
    predict("If both predictions match the field value, what have we learned?",
            {"Both combinations can explain this one value":"",
             "Both rainfall equations must be correct":"A change in C can compensate for an error in rainfall."},
            "Both combinations can explain this one value",
            "Different explanations can fit the same observations. This is equifinality.","t9_guess")
    st.write("**Fit** · practise on simulated gross loss. **Test** · try signed net redistribution. "
             "**Decide** · keep plausible alternatives before looking east.")


def choose():
    ss = st.session_state
    sites = list_sites("topo/LS_factor.tif")
    previous = next((ss[k] for k in ("t8_last_site","t7_last_site","t6_last_site","t4_last_site")
                     if ss.get(k) in sites),sites[0])
    site = st.selectbox("Orchard",sites,index=sites.index(previous))
    eight = ss.get("t8_analysis_"+site)
    seven = ss.get("t7_analysis_"+site)
    meta = eight["settings"] if eight else seven[1].meta if seven else {}
    source = meta.get("ensemble","Rebuilt Start 10")
    options = {"Rebuilt Start 10":None}
    options.update({p.name:p for p in (ROOT/"iMPACT-Start"/"results").glob(site+"_Ensemble_*")
                    if (p/"settings.csv").exists()})
    if source not in options:
        st.warning("The previous ensemble is unavailable. The reference maps are selected.")
    name = st.selectbox("Start 10 water maps",list(options),
                        index=list(options).index(source) if source in options else 0)
    folder = options[name]
    try:
        _,ensemble,data,table = lab.inputs(site,folder)
    except (ValueError,OSError,KeyError) as exc:
        st.error(f"Check the selected maps or choose the rebuilt ensemble. {exc}")
        st.stop()
    st.caption(f"{ensemble.meta['scenario']} · P fixed at {ensemble.meta['P']:g}. "
               "Calibration uses western sites only. Eastern targets stay hidden.")
    if source!=name:
        eight,meta = None,{}
    if eight:
        score = eight["scores"].set_index("factor").dropna()
        st.write(f"**Test 8 · {eight['model']} · {eight['output']}** · {meta['location']}")
        if len(score)>1:
            factors = score.drop(index="Dummy")
            lead = factors.PAWN.idxmax()
            clear = factors.loc[lead,"p05"]>score.loc["Dummy","p95"]
            st.write(f"**{lead}** had the highest median PAWN score ({factors.loc[lead,'PAWN']:.3f}). "
                     + ("Its range cleared the dummy." if clear else "Its range did not clear the dummy."))
        else:
            st.write("The last response had no ranking. Fixed inputs or an unchanged response can hide sensitivity.")
        st.caption("Sensitivity describes your simulation ranges. It cannot tell us whether the observations "
                   "identify a unique parameter value. The search uses the full notebook ranges.")
    st.page_link("pages/19_T8_Global_Sensitivity.py",label="Review the sensitivity experiment in Test 8")
    return site,folder,data,table,eight,meta


def practice(data,table,eight):
    st.info("Practice data · simulated gross losses at real sampling locations. These are not field measurements.")
    models = lab.eq.MODELS
    default = eight["model"].split("_")[0] if eight else "M1"
    model = st.selectbox("Water equation to fit",models,index=models.index(default))
    c = st.slider("Try a cover factor C",0.,1.,.20,.005,format="%.3f")
    west = data.points.loc[data.west].reset_index(drop=True).copy()
    potential = data.selected[models.index(model),data.west]
    west["Trial"] = potential*c
    trial = lab.rmse(west,"Trial")
    initial = table.loc[model,"RMSE_initial"]
    st.write(f"**{len(west)} western sites** · starting error **{initial:.2f}** at C = 0.20 · "
             f"your error **{trial:.2f} t/ha/yr**. Can you bring the points closer to the diagonal?")
    st.plotly_chart(scatter(west,"target","Trial",None,"Simulated target (t/ha/yr)",
                             "Your estimate (t/ha/yr)",agreement=True))
    st.caption("Root mean square error (RMSE) gives extra weight to large misses. Lower is better.")
    if st.toggle("Reveal the automatic fits"):
        row = table.loc[model]
        st.write(f"**{model} · C = {row.C_fit:.4f}** gives the smallest western RMSE "
                 f"(**{row.RMSE_fit:.2f} t/ha/yr**) between C = 0 and 1.")
        st.dataframe(table.round(4))
        st.write("Compare M1 with M5. They change the rainfall equation. How similar are their products R × C?")
        p = st.slider("Try a different practice factor P",.05,1.,1.,.05)
        required = row.C_fit*data.settings["P"]/p
        st.write(f"Keeping the fitted product C × P would require **C = {required:.3f}**. "
                 + ("This exceeds the allowed maximum." if required>1 else
                    "The gross predictions would be identical."))
        st.caption("This last experiment leaves the saved fits unchanged.")


def field(site,folder,eight,meta):
    st.subheader("Can the model explain soil gain as well as loss?",anchor=False)
    st.write("Fallout radionuclides (FRN) help estimate soil redistribution over time. "
             "Here a positive model rate represents loss and a negative one represents gain.")
    ss = st.session_state
    six = ss.get("t6_analysis_"+site)
    previous = (six or ss.get("t4_analysis_"+site,{})).get("settings",{})
    sources = [s for s in ["Pu","Cs"] if (ROOT/"Case_studies"/site/"soil_loss"/f"SL_{s}.xlsx").exists()]
    source = previous.get("source")
    tracer = st.radio("Tracer",sources,index=sources.index(source) if source in sources else 0,horizontal=True)
    if tracer!=source:
        previous,six = {},None
    signs = {"Unverified":0,"Positive Z means loss":1,"Positive Z means gain":-1}
    hypothesis = previous.get("hypothesis",previous.get("Z_hypothesis","Unverified"))
    st.write("If the original Z values are rates in t/ha/yr, how should their sign be read? "
             "Check the field documentation. Never pick the sign that minimises the error.")
    label = st.radio("Field hypothesis",list(signs),index=list(signs).index(hypothesis),
                     horizontal=True,key=f"t9_sign_{site}_{tracer}_{hypothesis}")
    st.page_link("pages/17_T6_Model_Performance.py",label="Revisit the Test 6 comparison")
    sign = signs[label]
    if not sign:
        st.info("Choose an explicit hypothesis here to unlock the 16 field fits. "
                "With unverified signs, Decide offers the practice results only.")
        return None
    data,grid,best = lab.fit(site,folder,tracer,sign)
    st.write(f"**{len(data.west)} western cores** · **{(~data.points.fit).sum()} reserved in the east**. "
             "All eligible western cores on the shared maps enter the fit, even if Test 6 used a smaller subset.")
    if meta:
        st.caption(f"Test 7 process scenario · {meta['passes']} passes per year. "
                   "Here k combines depth, density, travel and passes in one coefficient.")
    models = lab.field.MODELS
    model = st.selectbox("Water and tillage formulation",models,index=models.index(eight["model"]) if eight else 0)
    st.write("Try changing one parameter at a time. Can you beat the starting error without inspecting the automatic fit?")
    c = st.select_slider("Cover factor C",lab.field.C.tolist(),value=.20)
    tc = st.select_slider("Transport capacity scale TC₀ (t/yr)",lab.field.TC.tolist(),value=20)
    k = st.select_slider("Tillage coefficient k (t/m/yr)",lab.field.K.tolist(),value=.45)
    west,outlet = lab.manual(data,model,c,tc,k)
    ref = best.set_index("model").loc[model]
    st.write(f"Starting RMSE **{ref.initial_RMSE:.2f}** · trial **{lab.rmse(west,'Trial'):.2f} t/ha/yr** "
             f"· trial outlet yield **{outlet:.1f} t/yr**.")
    ids = west.ID.astype(str).tolist()
    focus = previous.get("focus_ID",previous.get("selected_ID"))
    if meta:
        at = west.loc[(west.row==meta["row"])&(west.col==meta["col"])]
        if len(at):
            focus = str(at.ID.iloc[0])
        else:
            st.caption("The previous simulation cell is not a western core for this tracer. Choose a western ID.")
    selected = st.selectbox("Inspect a western core",ids,index=ids.index(focus) if focus in ids else 0)
    i = ids.index(selected)
    st.plotly_chart(scatter(west,"target","Trial",i,"Assumed FRN (t/ha/yr)","Net loss (t/ha/yr)",agreement=True))
    p = west.iloc[i]
    st.write(f"**{selected}** · water **{p.Water:+.2f}** plus tillage **{p.Tillage:+.2f}** gives "
             f"**{p.Trial:+.2f}**. Assumed field rate **{p.target:+.2f} t/ha/yr**.")
    if six:
        pairs = six["points"]
        match = pairs.loc[(pairs.ID.astype(str)==selected)&(pairs.row==p.row)&(pairs.col==p.col)]
        if len(match):
            old = match.iloc[0]
            st.caption(f"Test 6 · single conditions {old.Combined:+.2f} · historical mean "
                       f"{old.combined_mean:+.2f} t/ha/yr. These are comparison values, not calibration targets.")
    if st.toggle("Show the automatic grid search"):
        st.write(f"**{len(grid):,} candidates** across 16 formulations. For **{model}**, the lowest RMSE "
                 f"is **{ref.RMSE:.2f} t/ha/yr** at C = {ref.C:g}, TC₀ = {ref.TC0:g} and k = {ref.k:g}.")
        profile = grid.loc[grid.model==model].groupby(["TC0","C"]).RMSE.min().unstack()
        fig = go.Figure(go.Heatmap(x=profile.columns,y=profile.index,z=profile.to_numpy(),
            colorscale="Viridis_r",hovertemplate="C %{x} · TC₀ %{y} · RMSE %{z:.2f}<extra></extra>"))
        fig.add_scatter(x=[c],y=[tc],mode="markers",marker=dict(symbol="x",size=12,color="#ff6633"),name="Trial")
        fig.add_scatter(x=[ref.C],y=[ref.TC0],mode="markers",marker=dict(symbol="circle-open",size=16,
                        color="#fff",line=dict(width=3)),name="Best")
        fig.update_layout(height=295,margin=dict(t=10,l=5,b=5,r=5),xaxis_title="C",yaxis_title="TC₀",showlegend=False)
        st.plotly_chart(fig)
        st.caption("Each cell shows the lowest RMSE over all k values. Cross · your C and TC₀. Ring · best grid pair.")
        st.dataframe(best.round(4))
        st.write(f"**{best.at_bound.sum()} of 16** optima touch a search limit. A boundary fit may reflect the chosen range.")
        if st.checkbox("Try lower capacities without changing the saved grid"):
            bounds = lab.challenge(site,folder,tracer,sign)
            st.write("TC₀ of 1 or 2.5 t/yr improves the minimum for "
                     f"**{(bounds.improvement>1e-9).sum()}** formulations. Compare the no-tillage column as well.")
            st.dataframe(bounds.round(3))
    return data,grid,best


def decide(site,data,table,real):
    st.subheader("How many explanations would you keep?",anchor=False)
    allowance = st.slider("Allow RMSE above the best western fit (%)",0,50,5)
    limit,keep = lab.eq.accepted(table,allowance)
    st.write(f"**Practice** · {keep.sum()} of 8 automatic fits have RMSE at or below "
             f"**{limit:.2f} t/ha/yr**. Each experiment has its own minimum.")
    if real is None:
        st.info("Only simulated targets are included. To compare field solutions, choose a sign hypothesis in Test.")
    else:
        evidence,grid,best = real
        pool = lab.field.accepted(grid,allowance)
        threshold = grid.RMSE.min()*(1+allowance/100)
        sign = "loss" if evidence.sign==1 else "gain"
        st.write(f"**{evidence.tracer} · positive Z means {sign}** · **{len(pool):,}** parameter sets from "
                 f"**{pool.model.nunique()} of 16** formulations meet the global limit of "
                 f"**{threshold:.3f} t/ha/yr**.")
        st.write(f"Their outlet predictions span **{pool.outlet_t_yr.min():.2f} to "
                 f"{pool.outlet_t_yr.max():.2f} t/yr**. The cores constrain local net loss. "
                 "The search did not use outlet measurements.")
        fields = {"Outlet yield":"outlet_t_yr","Cover":"C","Transport capacity":"TC0","Tillage":"k"}
        quantity = st.radio("Contrast the lowest and highest accepted values",list(fields),horizontal=True)
        extremes,delta = lab.contrast(evidence,pool,fields[quantity])
        st.dataframe(extremes[["model","C","TC0","k","RMSE","outlet_t_yr"]].round(4))
        if len(extremes)==1:
            st.info("All accepted sets agree on this quantity. Choose another or widen the allowance.")
        else:
            west = evidence.points.loc[evidence.points.fit]
            fig = go.Figure(go.Heatmap(z=delta,colorscale="RdBu_r",zmid=0,colorbar=dict(title="t/ha/yr"),
                hoverongaps=False,hovertemplate="Row %{y} · col %{x} · difference %{z:+.2f}<extra></extra>"))
            fig.add_scatter(x=west.col,y=west.row,text=west.ID,mode="markers",
                            marker=dict(size=6,color="#202b45",line=dict(width=1,color="white")),
                            hovertemplate="%{text}<extra></extra>")
            fig.update_layout(height=345,yaxis=dict(autorange="reversed",scaleanchor="x",visible=False),
                              xaxis_visible=False,margin=dict(l=4,r=4,b=4,t=5))
            st.plotly_chart(fig)
            st.write(f"Mean absolute difference **{np.nanmean(abs(delta)):.2f} t/ha/yr**. Red means more net loss "
                     "in the second solution, blue means less. Dots mark western cores.")
        st.caption("The allowance is a teaching choice. Accepted sets are not probabilities. "
                   "Similar fits can compensate for missing processes or a mismatch in time periods.")
    st.write("Which independent measurement could separate these explanations? Commit to the allowance "
             "before inspecting eastern observations.")
    if st.button("Freeze automatic fits for validation"):
        st.session_state["t9_frozen"] = dict(site=site, allowance=allowance,
            tracer=real[0].tracer if real else None, sign=real[0].sign if real else None,
            ensemble=data.settings["ensemble"], payload=lab.archive(site,(data,table),real,allowance))
    frozen = st.session_state.get("t9_frozen")
    if frozen:
        detail = "Practice only"
        if frozen["tracer"]:
            detail = "Practice and "+frozen["tracer"]+" · positive Z means "+("loss" if frozen["sign"]==1 else "gain")
        st.success(f"Frozen · {frozen['site']} · {detail} · {frozen['ensemble']} · {frozen['allowance']}% allowance.")
        st.caption("Continue to Test 10 in this tab to validate these frozen fits. The selection stays fixed "
                   "until you freeze again. For notebook Test 10, extract the ZIP into iMPACT-Test/results.")
        st.download_button("Download frozen fits and maps",frozen["payload"],
                           file_name=f"{frozen['site']}_Test9_calibration.zip",mime="application/zip")
    finish("Test 9","pages/21_T10_Validation.py","Next · Test 10 · Validation and predictive uncertainty")


def main():
    first,second,third,fourth = lesson_header(
        "Test 9","Model calibration","How many different models can explain the same field measurements?",
        "Western fits and equifinality",["Read","Fit","Test","Decide"],"🎛️")
    with first:
        read()
    with second:
        st.subheader("Can you fit cover by hand?",anchor=False)
        site,folder,data,table,eight,meta = choose()
        practice(data,table,eight)
    with third:
        real = field(site,folder,eight,meta)
    with fourth:
        decide(site,data,table,real)


if __name__ == "__main__":
    main()
