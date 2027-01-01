"""Explore 2 · Keep the model and the land comparable across scenarios."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT
from lesson_ui import finish, lesson_header, predict
from topography_experiment import viewer, layer_data
import baseline_experiment as lab


@st.fragment
def read():
    st.subheader("Did the farmer reduce erosion?",anchor=False)
    st.write("Four one-hectare plots lose 5, 10, 15 and 30 tonnes a year. Management stays the same, "
             "but the next survey misses one plot. Choose which plot disappears.")
    missing = st.radio("Missing plot",["A","B","C","D"],index=3,horizontal=True)
    values = np.array([5,10,15,30])
    labels = list("ABCD")
    totals = values.copy()
    totals[labels.index(missing)] = 0
    fig = go.Figure()
    for name,y,col in [("First survey",values,"#198d81"),("Next survey",totals,"#df8732")]:
        fig.add_bar(x=labels,y=y,marker_color=col,name=name,text=[str(v) if v else "?" for v in y],
                    textposition="outside",hoverinfo="skip")
    fig.update_layout(height=250,margin=dict(t=5,b=5,l=6,r=6),legend_orientation="h",
                      yaxis_title="Tonnes per year",yaxis_range=[0,38])
    st.plotly_chart(fig)
    st.write(f"The reported total falls from **60 to {totals.sum()} t/yr**. "
             f"The question mark means plot {missing} was not measured.")
    predict("What changed on the three plots surveyed twice?",
            {"Loss went down":"Compare the two bars for each plot with both measurements.",
             "Nothing":"","Loss went up":"All three pairs of bars have the same height."},
            "Nothing",f"Both surveys report {totals.sum()} t/yr for the same three plots. "
            "Missing coverage alone explains the apparent reduction.","e2_guess")
    st.caption("In Map, choose your reference landscape. In Test, try to make a worse scenario look better.")


def choose():
    ss = st.session_state
    choices = {}
    if "e1_landscape" in ss:
        choices["Explore 1 · your valley"] = "valley"
    choices.update(lab.baseline.source_choices(ROOT))
    for site in ("Montefrio","SantaCruz"):
        if "s10_reference_"+site in ss:
            choices["Start 10 · "+site+" · this session"] = "s10_reference_"+site
    source = st.selectbox("Reference landscape",list(choices))
    path = choices[source]
    st.page_link("pages/22_E1_Synthetic_Catchment.py",label="Change the synthetic landscape in Explore 1")
    if path=="valley":
        v,threshold,base,steep = ss["e1_landscape"]
        st.caption(f"Original relief · {v.model.relief} m · seed {v.model.seed} · gauge step {v.i} · "
                   f"{v.area:.2f} ha drained. Cells draining more than {threshold:g} ha are excluded.")
        return lab.synthetic(v,threshold,base,steep),None
    if isinstance(path,str):
        return lab.live_start(ss[path]),None
    reference = lab.disk(path)
    if path.parent.name!="Case_studies":
        return reference,None
    saved = ss.get("t9_frozen")
    options = {"Supplied reference":None}
    if saved and saved["site"]==reference.site:
        if saved["tracer"]:
            sign = "loss" if saved["sign"]==1 else "gain"
            options[f"Test 9 · frozen {saved['tracer']} · positive Z means {sign}"] = "field"
        options["Test 9 · frozen practice fits"] = "practice_set"
    options.update(lab.calibrated.calibration_choices(ROOT,reference.site))
    name = st.selectbox("Baseline model",list(options))
    choice = options[name]
    if choice is None:
        return reference,None
    if choice in ("field","practice_set"):
        run = lab.frozen(reference.site,saved,choice=="practice_set")
    else:
        run = lab.disk(path,choice)
    st.info(f"**{run.origin}** · {run.metadata['objective']} · "
            f"{run.metadata['west_RMSE']:.2f} t/ha/yr. This scenario uses gross hillslope loss only.")
    if "tracer" in run.metadata:
        meta = run.metadata
        st.caption(f"{meta['tracer']} · positive Z assumed to mean "
                   f"{'loss' if meta['Z_multiplier']==1 else 'gain'}. "
                   f"One western fit selected from {meta['accepted_sets']} accepted sets. "
                   "Transport and tillage influenced calibration but are excluded from the gross map.")
    return run,reference


def inspect(run):
    area = run.valid.sum()*run.ha
    st.write(f"**{run.site} · {area:.4f} ha** · mean **{np.nanmean(run.A):.2f} t/ha/yr** · "
             f"total **{np.nansum(run.A)*run.ha:,.2f} t/yr**.")
    st.caption(f"{run.origin} · rainfall erosivity R = {run.R:.2f} · cover C = {run.C:.4f} · "
               f"support practices P = {run.P:.3f}.")
    if run.metadata.get("scenario"):
        st.caption(str(run.metadata["scenario"]))
    layers = {"Gross loss":(run.A,"YlOrRd","t/ha/yr",2),"Soil K":(run.K,"YlGn","K",5),
              "Terrain LS":(run.LS,"YlOrBr","LS",2)}
    name = st.radio("Inspect a layer",list(layers),horizontal=True)
    ids = np.flatnonzero(run.valid)
    ss = st.session_state
    ka,kb,key = ["e2_"+x+"_"+run.site for x in ("a","b","viewer")]
    def reset():
        ss[ka] = int(np.nanargmax(run.A))
        ss[kb] = int(ids[np.argsort(run.A.flat[ids])[len(ids)//2]])
    if not all(k in ss and 0<=ss[k]<run.A.size and run.valid.flat[ss[k]] for k in (ka,kb)):
        reset()
    st.button("Compare the highest loss with a typical cell",on_click=reset)
    target = st.radio("Tap a coloured cell to move",["A","B"],index=1,horizontal=True)
    def pick():
        i = ss[key].picked
        if isinstance(i,int) and 0<=i<run.A.size and run.valid.flat[i]:
            ss[ka if target=="A" else kb] = i
    viewer(data=dict(layer_data(*layers[name]),a=ss[ka],b=ss[kb]),key=key,on_picked_change=pick)
    st.caption("A starts at the highest rate and B near the median. + marks a capped colour scale.")
    with st.expander("Select by cell number"):
        for label,k in [("A",ka),("B",kb)]:
            rank = k+"_rank"
            ss[rank] = int(np.searchsorted(ids,ss[k]))+1
            def change(field=k,index=rank):
                ss[field] = int(ids[ss[index]-1])
            st.number_input(f"Cell {label} in grid order",1,len(ids),key=rank,on_change=change)
    for letter,k in [("A",ka),("B",kb)]:
        i = ss[k]
        r,c = divmod(i,run.A.shape[1])
        st.write(f"**{letter} · row {r}, column {c}** · K {run.K.flat[i]:.5f} · LS {run.LS.flat[i]:.2f} "
                 f"· **{run.A.flat[i]:.2f} t/ha/yr** ({run.A.flat[i]*run.ha*1000:.1f} kg/yr in this cell).")
    with st.expander("How is the reference calculated?"):
        st.write("Multiply R × K × LS × C × P at each valid cell. Multiply each rate by the cell area "
                 f"({run.ha:.4f} ha) and add the resulting masses. This estimates gross sheet and rill erosion.")
        if run.metadata:
            st.dataframe(pd.Series(run.metadata,dtype=object).astype(str).rename("Source details"))
    return ss[ka],ss[kb]


def test(run,points):
    st.subheader("Can missing land hide an increase?",anchor=False)
    st.write("Keep rainfall and cover unchanged first. Hide the highest losses, then the lowest. "
             "Next increase rainfall erosivity by 25% and check whether the reported total still falls.")
    a,b = st.columns(2)
    pattern = a.selectbox("Which cells go missing?",lab.PATTERNS)
    missing = b.slider("Missing land (%)",0,40,10,5)
    change = a.slider("Rainfall erosivity change (%)",-50,100,0,5)
    maximum = min(50,max(0,int(np.floor((1/run.C-1)*20))*5))
    c_change = b.slider("Cover factor change (%)",-90,maximum,0,5)
    st.caption("Lower C means more protection. Random removal uses seed 42. Missing cells have unknown rates.")
    settings = dict(r_change=change,cut=-c_change,missing=missing,pattern=pattern)
    out = lab.simulate(run,**settings)
    a,b = st.columns(2)
    a.metric("Different areas",f"{out.after/out.full-1:+.1%}")
    b.metric("Same cells",f"{out.after/out.before-1:+.1%}" if out.before>0 else "Undefined")
    if out.after<out.full and out.after>out.before:
        st.warning("The reported total fell, yet the same land now loses more soil.")
    st.write(f"**{out.common.sum()*run.ha:.4f} ha** remain. Excluded cells account for "
             f"**{out.omitted:.2f} t/yr** of the original loss.")
    layer = st.radio("Show",["Survey coverage","Baseline","Scenario","Change"],horizontal=True)
    if layer=="Survey coverage":
        z = np.where(run.valid,out.common.astype(float),np.nan)
        fig = go.Figure(go.Heatmap(z=z,colorscale=[[0,"#df8732"],[1,"#159681"]],zmin=0,zmax=1,
                                   showscale=False,hoverinfo="skip"))
        st.caption("Green · surveyed twice. Orange · missing from the scenario. Blank · outside the reference.")
    else:
        delta = out.trial-run.A
        top = max(np.nanpercentile([run.A,out.trial],98),1e-8)
        scale = max(float(np.nanmax(abs(delta))),1e-8)
        diff = layer=="Change"
        z = {"Baseline":run.A,"Scenario":out.trial,"Change":delta}[layer]
        fig = go.Figure(go.Heatmap(z=z,colorscale="RdBu_r" if diff else "YlOrRd",
            zmin=-scale if diff else 0,zmax=scale if diff else top,colorbar=dict(title="t/ha/yr"),
            hoverongaps=False,hovertemplate="Row %{y} · col %{x} · %{z:.2f} t/ha/yr<extra></extra>"))
        st.caption("Change is scenario minus baseline. Red means an increase, blue a decrease." if diff else
                   "Both rate maps use the same scale capped at their pooled 98th percentile.")
    for letter,i in zip("AB",points):
        r,c = divmod(i,run.A.shape[1])
        fig.add_scatter(x=[c],y=[r],mode="markers+text",text=[letter],textposition="top center" if letter=="A"
                        else "bottom center",marker=dict(color="#243b5a",size=9,line=dict(color="white",width=1)))
    fig.update_layout(height=345,showlegend=False,margin=dict(t=18,b=15,l=5,r=5),
                      xaxis_visible=False,yaxis=dict(visible=False,autorange="reversed",scaleanchor="x"))
    st.plotly_chart(fig)
    for letter,i in zip("AB",points):
        value = f"{out.trial.flat[i]:.2f} t/ha/yr" if out.common.flat[i] else "missing"
        st.caption(f"{letter} · {run.A.flat[i]:.2f} t/ha/yr → {value}")
    st.dataframe(out.table.round(4))
    return out,settings


def decide(run,reference,out,settings):
    st.subheader("What can you claim about the scenario?",anchor=False)
    paired = out.after-out.before
    st.write(f"On the same **{out.common.sum()*run.ha:.4f} ha**, estimated loss changes by "
             f"**{paired:+,.2f} t/yr**. Subtracting the **{out.omitted:,.2f} t/yr** on omitted land "
             f"gives the apparent difference of **{out.after-out.full:+,.2f} t/yr**.")
    fig = go.Figure(go.Bar(y=["Full baseline","Shared baseline","Shared scenario"],
        x=[out.full,out.before,out.after],orientation="h",marker_color=["#8392a5","#159681","#df8732"]))
    fig.update_layout(height=215,margin=dict(l=5,r=12,t=6,b=5),yaxis_autorange="reversed",
                      xaxis_title="Gross soil loss (t/yr)")
    st.plotly_chart(fig)
    st.write(f"Shared baseline **{out.before:,.2f}** → scenario **{out.after:,.2f} t/yr**. "
             "The experiment cannot establish a change on the missing land.")
    with st.expander("How much cover would offset the change in rainfall?"):
        required = run.C/(1+settings["r_change"]/100)
        st.write(f"With soil, slope and practices fixed, multiply the rainfall and cover ratios. "
                 f"The current product is **{out.multiplier:.3f}**. To restore the original rate, "
                 f"C would need to be **{required:.4f}** ({required/run.C-1:+.1%}).")
        if required>1:
            st.warning("That exceeds the maximum C of 1. Cover alone cannot restore this rate.")
        elif settings["r_change"]<0:
            st.caption("Less erosive rain already reduces loss. Raising C would undo that benefit.")
    if reference is not None:
        st.write("**Did the farmer change anything, or did we switch models?**")
        shared = reference.valid & out.common
        x,y = [a.A[shared].sum()*a.ha for a in (reference,run)]
        if min(x,y)>0:
            comparisons = pd.DataFrame({"Baseline":[x,y],"Scenario":[x*out.multiplier,y*out.multiplier]},
                                       index=["Reference","Calibrated"])
            comparisons["Change (t/yr)"] = comparisons.Scenario-comparisons.Baseline
            st.dataframe(comparisons.round(3))
            st.write(f"On **{shared.sum()*run.ha:.4f} ha** the within-model change is "
                     f"**{out.multiplier-1:+.1%}** for both models. Comparing the calibrated scenario with "
                     f"the reference baseline instead gives **{y*out.multiplier/x-1:+.1%}**.")
        else:
            st.info("A comparison needs positive baseline totals on the same cells in both models.")
    st.write("Report the source, shared area and change in tonnes per year. "
             "What would you need to know about the missing land before advising the grower?")
    with st.expander("Save the reference and the experiment"):
        st.write("The ZIP includes K, LS, both rates, their difference, a common-area mask and the comparison tables. "
                 "Extract it into iMPACT-Explore/results. The storm notebook uses Montefrio baselines.")
        if st.checkbox("Prepare ZIP"):
            st.download_button("Download baseline and comparison",lab.archive(run,out.trial,settings),
                               file_name=f"{run.site}_Baseline.zip",mime="application/zip")
    finish("Explore 2","pages/24_E3_Storm_Intensity.py","Next · Explore 3 · Rainfall scenarios and storm intensity")


def main():
    first,second,third,fourth = lesson_header(
        "Explore 2","A baseline for scenario comparisons",
        "If the map gets smaller, can we still tell whether erosion changed?",
        "Same land, same model",["Read","Map","Test","Decide"],"📏")
    with first:
        read()
    with second:
        st.subheader("Which land does the baseline represent?",anchor=False)
        try:
            run,reference = choose()
        except (ValueError,KeyError,OSError) as exc:
            st.warning(f"Check the selected inputs or choose a supplied reference. {exc}")
            for tab in (third,fourth):
                tab.info("Choose a usable reference in Map first.")
            return
        points = inspect(run)
    with third:
        out,settings = test(run,points)
        if run.site=="Montefrio":
            st.session_state["e2_land"] = (run, reference)
            st.session_state["e2_montefrio"] = dict(
                source=f"{run.origin} · {run.source}", R=float(run.R),
                area_ha=float(run.valid.sum()*run.ha), baseline_t_yr=float(out.full))
    with fourth:
        decide(run,reference,out,settings)


if __name__ == "__main__":
    main()
