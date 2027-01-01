"""Test 3 · Locate and explain sensitivity in an interpolated map."""
import numpy as np
import streamlit as st

from ui import ROOT, list_sites
from lesson_ui import lesson_header, predict, finish
from field_viewer import viewer
import interpolation_experiment as interpolation
import uncertainty_experiment as lab


@st.cache_data(max_entries=6,show_spinner="Reading sample locations…")
def load(site,plan):
    folder = ROOT/"Case_studies"/site
    raw = interpolation.load(folder,folder/"soil/K_factor.xlsx",plan,
                             interpolation.lab.FIELD if plan is None else interpolation.lab.DEMO)
    return lab.adapt(raw,"K" if plan is None else "m")


@st.cache_data(max_entries=8,show_spinner="Rebuilding maps from the same subsets…")
def simulate(site,variable,frame,_data,powers,keep,repeats,seed,base):
    # Site fixes the grid. The complete sample table keys coordinates, IDs and values.
    return lab.run(_data,powers,keep,repeats,seed,base)


@st.fragment
def read():
    st.subheader("Can three maps agree and still be wrong?",anchor=False)
    st.write("At two sites, three maps give the green estimates below. The orange line marks the "
             "known value of 7 at both sites.")
    st.plotly_chart(lab.example(),config={"displayModeBar":False})
    st.caption("A · 3.9, 4.0, 4.1　　　 B · 6, 7, 8")
    predict("Which site has the tighter group but the larger error in its average?",
            {"A":"","B":"The predictions at B are further apart. Their average is exactly 7.",
             "Neither":"Compare each group’s centre with the orange line."},"A",
            "At A the maps cluster around 4. Their average misses by 3. Agreement alone cannot establish accuracy.",
            "t3_guess")
    st.write("In **Vary**, change the samples and the influence of distance. In **Test**, "
             "hide a known value to check whether the maps deserve your confidence.")


def inputs():
    sites = list_sites("soil/K_factor.xlsx")
    previous = st.session_state.get("t2_last_site",st.session_state.get("t1_last_site",sites[0]))
    site = st.selectbox("Orchard",sites,index=sites.index(previous) if previous in sites else 0,
                        format_func=lambda s: {"Montefrio":"Montefrío","SantaCruz":"Santa Cruz"}.get(s,s))
    session = st.session_state.get("t2_run_"+site)
    saved = st.session_state.get("t1_plan_"+site)
    options = {}
    if session:
        options[f"Test 2 · {session['method']} · {session['source']}"] = "run"
    if saved and (not session or session["design"] != saved[1]):
        options[f"Test 1 · {saved[1]['method']} · {len(saved[0])} sites · elevation"] = "plan"
    if not session or session["units"]!="K":
        options["Supplied measurements · soil erodibility K"] = "K"
    source = st.selectbox("Starting map and locations",list(options),key="t3_source_"+site)
    kind = options[source]
    ref = session if kind=="run" else None
    if ref:
        units = ref["units"]
        data = lab.adapt(ref["data"],units)
        base = ref["settings"]["power"]
        design = ref["design"]
        st.caption(f"Your {ref['method']} map and selected cell come from Test 2. "
                   f"The experiment varies IDW around the Test 2 power of {base:g}. "
                   "It does not estimate uncertainty across interpolation methods.")
    else:
        plan,design = saved if kind=="plan" else (None,None)
        units = "m" if plan is not None else "K"
        data = load(site,plan)
        base = st.slider("Reference IDW power",.5,10.,2.,.5)
    if units=="m":
        st.info("Practice with elevation in metres. The terrain map supplies the known values at your sites. "
                "The soil measurement sheet stays unchanged.")
    elif units=="Z":
        st.info("Using the measured Z values from your workbook in their original units.")
    with st.expander("Bring another design or map"):
        st.write("Follow the lesson links in the same tab. Test 1 passes the planned locations. "
                 "Test 2 also passes the values, method, IDW power and selected cell.")
        st.page_link("pages/12_T1_Soil_Sampling.py",label="Test 1 · Choose sampling locations")
        st.page_link("pages/13_T2_Spatial_Interpolation.py",label="Test 2 · Compare maps")
    return data,ref,units,base,source,design


def settings(data,base):
    mode = st.radio("What should change?",["Both","Samples only","Power only"],horizontal=True)
    st.write("Each draw keeps a random set of different sites. We use exactly the same sites for each "
             "power in that draw. Higher powers give nearby points more influence.")
    keep = 100 if mode=="Power only" else st.slider("Keep this share of sites (%)",40,100,75,5)
    if mode=="Samples only":
        powers = (base,)
    else:
        low,high = st.slider("IDW power range",.5,10.,(max(.5,base-1.),min(10.,base+1.)),.5,
                             help="Set both handles to the same value to hold the power fixed.")
        powers = tuple(float(p) for p in np.arange(low,high+.01,.5))
    with st.expander("Repeat the experiment"):
        repeats = st.select_slider("Random draws",[10,30,60],value=30,disabled=keep==100)
        seed = st.slider("Draw number (random seed)",0,100,42,disabled=keep==100)
        st.caption("Change the seed to see whether a suggested sampling location stays important.")
    result = simulate(data.site,data.variable,data.frame,data,powers,keep,repeats,seed,base)
    count,size = result["subsets"].shape
    st.write(f"**{size} of {len(data.values)} sites** per draw · {count} draws × {len(powers)} powers "
             f"= **{count*len(powers)} maps**. Powers run from {powers[0]:g} to {powers[-1]:g}.")
    if size==len(data.values):
        st.caption("All locations are retained after rounding, so there is only one possible subset.")
    if count*len(powers)==1:
        st.info("One map has zero spread by definition. Try hiding a sample in Test to check its accuracy.")
    return result,mode


def explore(data,result,ref,units,digits,tag):
    maps = result["layers"]
    sd = maps["total_sd"]
    eligible = result["eligible"]
    choices = {"Total spread":"total_sd","Samples":"sample_sd","Power":"power_sd","Mean":"mean"}
    if ref:
        choices["Test 2 map"] = "reference"
    name = st.radio("Inspect a layer",list(choices),horizontal=True)
    layer = choices[name]
    values = ref["reference"] if layer=="reference" else maps[layer]
    maximum = float(np.nanmax(sd))
    st.write("Spread is the standard deviation (SD) across the maps. Darker red means greater disagreement. "
             "All three spread layers share a scale. The mean and reference use the sample colour range.")
    ids = np.flatnonzero(data.mask)
    key,chart = tag+"_cell",tag+"_map"
    if key not in st.session_state:
        st.session_state[key] = int(ref["cell"] if ref else ids[len(ids)//2])
    a,b = st.columns(2)
    if a.button("Find the largest unsampled spread",disabled=not eligible.any() or maximum<1e-12):
        st.session_state[key] = int(np.nanargmax(np.where(eligible,sd,np.nan)))
    if ref and b.button("Return to my Test 2 cell"):
        st.session_state[key] = int(ref["cell"])
    def pick():
        i = st.session_state[chart].picked
        if isinstance(i,int) and 0<=i<data.mask.size and data.mask.flat[i]:
            st.session_state[key] = i
    cell = st.session_state[key]
    st.caption("Dark dots show the original sites. Click a cell to move the pink ring. "
               + ("It starts at your Test 2 location." if ref else "It starts at the middle cell in row order."))
    payload = lab.inspector(data,values,cell,units,digits,maximum if layer.endswith("_sd") else None)
    viewer(data=payload,key=chart,on_picked_change=pick)
    rank = tag+"_rank"
    st.session_state[rank] = int(np.searchsorted(ids,cell))+1
    def move():
        st.session_state[key] = int(ids[st.session_state[rank]-1])
    st.number_input("Catchment cell in row order",1,len(ids),key=rank,on_change=move)
    r,c = np.unravel_index(cell,data.mask.shape)
    mean,total,sample,power = [maps[k][r,c] for k in ("mean","total_sd","sample_sd","power_sd")]
    st.write(f"**Row {r}, column {c}** · {'unsampled' if eligible[r,c] else 'sampled'} · "
             f"mean **{mean:.{digits}f} {units}** · total SD **{total:.{digits}f} {units}**.")
    if ref:
        v = ref["reference"][r,c]
        st.caption(f"Test 2 · {ref['method']} · "+(f"{v:.{digits}f} {units}" if np.isfinite(v) else "No estimate here"))
    if total>1e-12:
        share = (sample/total)**2
        st.progress(float(np.clip(share,0,1)),text=f"Share of variance from changing samples · {share:.1%}")
        st.write(f"The other **{1-share:.1%}** comes from varying power within each draw.")
    else:
        st.write("The estimates agree here. No variance to divide between the two sources.")
    with st.expander("How do the two sources add up?"):
        st.write(f"Sample SD is **{sample:.{digits}f}** across the draw averages. Power SD is "
                 f"**{power:.{digits}f}** after averaging the within-draw variances and taking the square root. "
                 "The power component includes any change in the effect of power between draws.")
        st.latex(r"SD_{total}^2 = SD_{samples}^2 + SD_{power}^2")
        st.caption("Every draw and power has equal weight. These shares depend on your choices. "
                   "They are not probabilities or confidence limits.")
    return r,c


def test(data,result,ref,units,digits,base,tag):
    st.subheader("Can the maps agree on a bad estimate?",anchor=False)
    st.write("Hide each site once, using every other site. Compare the spread across your chosen powers "
             f"with the actual error at reference power {base:g}. This check uses no random subsets.")
    errors = result["errors"]
    labels = [f"{i+1} · {v}" for i,v in enumerate(errors.ID)]
    key = tag+"_hidden"
    a,b = st.columns(2)
    if a.button("Find the closest agreement",disabled=errors.power_sd.max()<1e-12):
        st.session_state[key] = labels[errors.power_sd.idxmin()]
    if b.button("Find the largest error"):
        st.session_state[key] = labels[errors.absolute_error.idxmax()]
    index = labels.index(st.selectbox("Hide a sample",labels,key=key))
    row = errors.iloc[index]
    estimate = row[f"prediction_p{base:g}"]
    st.write(f"IDW predicts **{estimate:.{digits}f} {units}**. The SD across powers is "
             f"**{row.power_sd:.{digits}f} {units}**. Would you expect the known value to be higher or lower?")
    if ref and ref["method"]!="IDW":
        other = ref["predictions"][index]
        st.caption("Test 2 · "+ref["method"]+" with this site hidden · "+
                   (f"{other:.{digits}f} {units}" if np.isfinite(other) else "No estimate"))
    if st.checkbox("Reveal the known value and the effect on the map",key=f"{tag}_show_{index}"):
        st.write(f"Known value **{row.Z:.{digits}f} {units}** · prediction minus known "
                 f"**{estimate-row.Z:+.{digits}f} {units}**.")
        fig,maximum = lab.influence(data,index,base)
        st.plotly_chart(fig)
        st.caption(f"The ring marks the hidden site. Red shows where removing it changes the IDW map most. "
                   f"Maximum absolute change · {maximum:.{digits}f} {units}. The map uses cell centres. "
                   "The error above uses the exact sample coordinates.")
    with st.expander("Compare all hidden sites and powers"):
        st.write("MAE averages absolute errors. RMSE gives large errors more weight. "
                 "Both use all omitted sites, including boundary sites. Test 2 compared only sites "
                 "where all five methods could predict. The reference power and power 2 are included here for comparison.")
        st.dataframe(result["metrics"].round(digits+2),hide_index=True)
        st.dataframe(errors[["ID","Z","power_sd","absolute_error"]].sort_values("power_sd").round(digits+2),
                     hide_index=True)
    mask = result["eligible"]
    if data.dem is not None and mask.any():
        st.subheader("Check the cells between samples",anchor=False)
        layers = result["layers"]
        residual = abs(layers["mean"][mask]-data.dem[mask])
        spread = layers["total_sd"][mask]
        st.write(f"Across **{mask.sum():,} unsampled cells**, the mean map misses elevation by "
                 f"**{residual.mean():.2f} m** on average. At the largest error ({residual.max():.2f} m), "
                 f"the spread is **{spread[residual.argmax()]:.2f} m**.")
        st.caption("The terrain map provides a known answer for practice. The exercise cannot establish soil accuracy.")


def decide(data,result,ref,units,digits,source,design,mode,cell):
    st.subheader("Where would you investigate next?",anchor=False)
    sd = result["layers"]["total_sd"]
    r,c = cell
    st.write(f"**{data.site} · {source}**. Your selected cell ({r}, {c}) has SD "
             f"**{sd[cell]:.{digits}f} {units}**. The average cell SD is **{np.nanmean(sd):.{digits}f} {units}**.")
    mask = result["eligible"]
    if not mask[cell]:
        st.info("A sample already falls in this cell. Return to Vary to inspect a gap before proposing a new location.")
    if mask.any() and np.nanmax(sd[mask])>1e-12:
        candidate = np.unravel_index(np.nanargmax(np.where(mask,sd,np.nan)),sd.shape)
        st.write(f"The largest spread away from samples is **{sd[candidate]:.{digits}f} {units}** "
                 f"at row {candidate[0]}, column {candidate[1]}. Change the draw number in Vary. "
                 "Does the same area stand out?")
    st.write("Consider access, missing terrain types and the consequences of a wrong estimate. "
             "High spread flags a place to investigate. Another sample there may still add little information.")
    if units=="K":
        with st.expander("How much could this affect soil loss?"):
            ls = st.slider("Hypothetical terrain factor LS",0.,40.,10.,.5)
            st.metric("Soil loss SD from K alone",f"{700*sd[cell]*ls*.2:.2f} t/ha/yr")
            st.caption("For this cell only, hold R at 700, C at 0.20 and P at 1. "
                       "The LS slider changes this example only.")
    with st.expander("Save the experiment"):
        st.write("Download the mean, total SD and two component SD maps with settings, "
                 "retained sample IDs and hidden-site checks. Practice layers contain elevation in metres.")
        if st.checkbox("Prepare the download"):
            meta = dict(mode=mode,source=source,row=r,col=c)
            if ref:
                meta.update({"test2_"+k:v for k,v in ref["settings"].items()})
            if design:
                meta.update({"test1_"+k:v for k,v in design.items()})
            name,buf = lab.archive(data,result,meta)
            st.download_button("Download maps and checks",buf,file_name=name,mime="application/zip")
    finish("Test 3","pages/15_T4_Observed_Erosion.py","Next · Test 4 · Interpret field evidence")


def main():
    first,second,third,fourth = lesson_header(
        "Test 3","Find where the map changes most",
        "You can collect one more sample. Would you choose the place where your maps disagree most?",
        "Spatial interpolation uncertainty",["Read","Vary","Test","Decide"],"🎯")
    with first:
        read()
    with second:
        st.subheader("What makes the estimate change?",anchor=False)
        data,ref,units,base,source,design = inputs()
        digits = 2 if units=="m" else 6
        tag = f"t3_{data.site}_{source}_{design}_{ref['cell'] if ref else 'default'}"
        result,mode = settings(data,base)
        cell = explore(data,result,ref,units,digits,tag)
    with third:
        test(data,result,ref,units,digits,base,tag)
    with fourth:
        decide(data,result,ref,units,digits,source,design,mode,cell)


if __name__ == "__main__":
    main()
