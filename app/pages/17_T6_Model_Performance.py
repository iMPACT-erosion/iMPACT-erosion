"""Test 6 · Evaluate model performance using the evidence from Tests 4 and 5."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from observations_experiment import scatter
import performance_experiment as lab

LABELS = lab.frn.LABELS
SIGNS = {"Unverified": 0, "Positive Z means loss": 1, "Positive Z means gain": -1}


@st.fragment
def read():
    st.subheader("Can the pattern be right and the amounts wrong?", anchor=False)
    y = np.array([4., 12., 6., 24., 16., 8.])
    st.write("Six invented field sites lie along a slope. A model adds 5 t/ha/yr at every site.")
    predict("What happens to the correlation?",
            {"It stays at 1": "", "It falls below 1": "Look at the spacing between the two profiles."},
            "It stays at 1", "An equal shift preserves the pattern. It changes every predicted amount.", "t6_guess")
    a,b = st.columns(2)
    shift = a.slider("Add to each rate (t/ha/yr)", -10, 20, 5)
    scale = b.slider("Multiply the original rates by", 0., 2., 1., .1)
    p = scale*y + shift
    if st.toggle("Swap the two largest predictions"):
        p[[3,4]] = p[[4,3]]
    fig = go.Figure()
    for name,v,symbol,color in [("Field",y,"circle","#159681"),("Model",p,"diamond","#dd8834")]:
        fig.add_scatter(x=list("ABCDEF"), y=v, name=name, mode="lines+markers",
                        marker=dict(symbol=symbol,size=10,color=color),
                        line=dict(dash="dash" if name=="Model" else "solid"))
    fig.update_layout(height=260,margin=dict(t=8,b=5,l=5,r=5),legend_orientation="h",
                      yaxis_title="Net loss (t/ha/yr)")
    st.plotly_chart(fig)
    s = lab.scores(y,p)
    r = f"{s['r']:.2f}" if np.isfinite(s["r"]) else "undefined for a flat line"
    st.write(f"Correlation is **{r}**. The average signed error is **{s['Bias']:+.1f}** "
             f"and the average absolute error is **{s['MAE']:.1f} t/ha/yr**.")
    st.caption("Try a multiplier of 2 with zero added. Then swap the peaks. "
               "These controls never change your field results.")
    st.write("In Match, predict whether accounting for past management will improve the fit.")


def match():
    st.subheader("Which samples can we compare?", anchor=False)
    sites = list_sites()
    state = st.session_state
    previous = state.get("t5_last_site",state.get("t4_last_site",sites[0]))
    site = st.selectbox("Orchard",sites,index=sites.index(previous))
    four = state.get("t4_analysis_"+site)
    five = state.get("t5_analysis_"+site)
    meta = four["settings"] if four else {}
    sources = [s for s in ("Pu","Cs") if (ROOT/"Case_studies"/site/"soil_loss"/f"SL_{s}.xlsx").exists()]
    source = st.radio("Fallout radionuclide (FRN) tracer",sources,horizontal=True,
                      index=sources.index(meta["source"]) if meta.get("source") in sources else 0)
    if four and meta["source"] != source:
        st.info("The Test 4 selection uses another source. Tree mounds remain descriptive. "
                "Only a matching tracer can supply the Test 4 run and sign.")
        four,meta = None,{}
    if four or five:
        if st.toggle("Use reference runs instead of session results"):
            four,five,meta = None,None,{}
    st.write("**Test 4 · Single set of conditions**")
    filter_label = "all drainage areas" if meta.get("D8_limit") is None else f"D8 limit {meta['D8_limit']}"
    st.write(f"Your run · {meta['start11']} · {filter_label}" if four else
             "Rebuilt Start 11 reference with default transport and tillage.")
    st.page_link("pages/15_T4_Observed_Erosion.py",label="Change the field selection in Test 4")
    st.write("**Test 5 · Annual reconstruction**")
    if five:
        cfg = five["settings"]
        st.write(f"Your run · cover factor {cfg['initial_C']:g} → {cfg['after_C']:g} from {cfg['change_year']} "
                 f"· passes {cfg['passes_before']} → {cfg['passes_after']} from {cfg['tillage_change']}.")
    else:
        st.write("Rebuilt reference · 90% rainfall coverage · cover factor 0.20 → 0.10 · two passes → none.")
    st.page_link("pages/16_T5_Erosion_History.py",label="Change the reconstruction in Test 5")
    west = lab.samples(site,source)
    static = four["pairs"] if four else lab.snapshot(site,source)
    if five:
        past = five["pairs"].query("source == @source")
        years = five["years"]
    else:
        past,years = lab.history(site,source)
    try:
        pairs = lab.frn.common_samples(west,static,past)
    except (ValueError,KeyError) as exc:
        st.error(f"Check the upstream runs and repeat Tests 4 and 5. {exc}")
        st.stop()
    st.write(f"**{len(pairs)} of {len(west)} western samples** match by ID, grid cell and recorded Z. "
             "Eastern samples stay separate for later validation.")
    st.caption(f"Annual means use {len(years)} retained years · "+", ".join(map(str,years)))
    if len(pairs)<2:
        st.warning("At least two common sites are needed. Try the reference runs or relax the Test 4 filter.")
        st.stop()
    st.write("Z is the original spreadsheet value. Until you assume its units and sign, "
             "compare only the order of sites. Never choose a sign because it improves a score.")
    hypothesis = st.radio("If Z represents net redistribution in t/ha/yr, which sign will you explore?",
                          list(SIGNS), index=list(SIGNS).index(meta.get("Z_hypothesis","Unverified")),
                          key=f"t6_sign_{site}_{source}_{meta.get('Z_hypothesis')}")
    guess = st.radio("Which combined estimate do you expect to have smaller absolute errors on average?",
                     ["Single conditions","Annual reconstruction","Too close to tell"],index=None)
    settings = dict(site=site,source=source,hypothesis=hypothesis,prediction=guess,years=" ".join(map(str,years)),
                    snapshot="session" if four else "reference",history="session" if five else "reference")
    for prefix,data in [("T4",meta),("T5",five["settings"] if five else {})]:
        settings.update({prefix+"_"+k:v for k,v in data.items()})
    return pairs,settings,meta.get("selected_ID")


def test(pairs,settings,focus):
    st.subheader("Where does the model miss?",anchor=False)
    sign = SIGNS[settings["hypothesis"]]
    key = st.selectbox("Estimate to inspect",list(LABELS),index=6,format_func=LABELS.get)
    st.caption("4 uses one set of conditions. 5 averages the retained years. "
               "Combined adds net water loss and tillage. Gross loss ignores deposition.")
    if key not in ("Combined","combined_mean"):
        st.info("This component helps explain discrepancies. The tracer reflects net redistribution from multiple processes.")
    limit = st.slider("Plan a visit above this net loss (t/ha/yr)",0.,max(10.,float(np.ceil(pairs.Z.abs().max()))),
                      10.,.5) if sign else None
    frame,table = lab.assess(pairs,sign,key,limit)
    ids = frame.ID.astype(str).tolist()
    if focus and focus not in ids:
        st.caption("The Test 4 point is outside the common western set. Choose a matching point below.")
    tag = f"t6_id_{settings['site']}_{settings['source']}_{focus}"
    selected = st.selectbox("Follow one sample",ids,index=ids.index(focus) if focus in ids else 0,key=tag)
    i = ids.index(selected)
    settings.update(model=LABELS[key],focus_ID=selected,threshold=limit)
    a,b = st.columns(2)
    a.write("**Prediction minus assumed field rate**" if sign else "**Predicted rate**")
    a.plotly_chart(lab.map_sites(frame,"error" if sign else key,i))
    b.write("**Agreement**" if sign else "**Recorded pattern**")
    fig = scatter(frame,"assumed_FRN" if sign else "Z",key,i,
                  "Assumed field rate" if sign else "Recorded Z","Model (t/ha/yr)",agreement=bool(sign))
    if sign:
        fig.add_vline(x=limit,line_dash="dot",line_color="#999")
        fig.add_hline(y=limit,line_dash="dot",line_color="#999")
    b.plotly_chart(fig)
    st.caption("The pink rings mark your sample. On the map red means positive and blue means negative. "
               + ("The diagonal shows agreement. Dotted lines mark the visit threshold." if sign else
                  "The axes use different quantities until you choose a sign in Match."))
    row = frame.iloc[i]
    st.write(f"**{selected}** · recorded Z **{row.Z:.2f}** · model **{row[key]:+.2f} t/ha/yr**.")
    bars = go.Figure(go.Bar(x=[row[k] for k in LABELS],y=list(LABELS.values()),orientation="h",
                            marker_color=["#159681"]*4+["#dd8834"]*3))
    if sign:
        bars.add_vline(x=row.assumed_FRN,line_color="#ed4474",line_dash="dash")
        st.write(f"Pink line · assumed field rate **{row.assumed_FRN:+.2f}** · error **{row.error:+.2f} t/ha/yr**. "
                 + ("Missed visit." if row.missed else "Extra visit." if row.extra else
                    "Both indicate a visit." if row[key]>limit else "Both fall at or below the threshold."))
    bars.update_layout(height=280,yaxis_autorange="reversed",xaxis_title="Loss (+) or gain (−) in t/ha/yr",
                       margin=dict(t=8,b=8,l=5,r=5))
    st.plotly_chart(bars)
    if sign:
        a,b,c = st.columns(3)
        for column,name in zip((a,b,c),["Bias","MAE","RMSE"]):
            column.metric(name,f"{table.loc[key,name]:.2f}")
        st.caption("All three errors are in t/ha/yr. Positive bias means the model predicts too much net loss.")
    else:
        st.info("Only rank association with raw Z is available. Choose a sign hypothesis in Match to test errors and visits.")
    with st.expander("Compare all seven estimates"):
        st.write("Raw rho compares the ordering of sites with recorded Z. Correlation r tracks a straight-line "
                 "relationship. Even a perfect r or r² can hide a bias. MAE averages absolute errors. "
                 "RMSE gives more weight to large errors. Negative NSE means the field mean beats the model "
                 "on squared error. A blank indicates an undefined statistic.")
        st.dataframe(table.rename(index=LABELS).round(3))
        st.dataframe(frame.round(3),hide_index=True)
    return frame,table,i


def decide(frame,table,i,settings):
    st.subheader("Would history change your field plan?",anchor=False)
    st.write(f"**{settings['site']} · {settings['source']} · {settings['hypothesis']}**")
    if "error" in frame:
        delta = frame.delta_abs_error
        before,after = table.loc["Combined"],table.loc["combined_mean"]
        if settings["prediction"]:
            st.write(f"Your prediction · **{settings['prediction']}**. Does it hold when you leave one sample out?")
        st.write(f"Across **{len(frame)} sites**, combined mean absolute error changes from "
                 f"**{before.MAE:.2f}** to **{after.MAE:.2f} t/ha/yr** with history.")
        st.write(f"Change in error · **{delta.mean():+.2f}** with all sites and **{delta.drop(i).mean():+.2f} "
                 f"t/ha/yr** without **{frame.ID[i]}**. Negative means history reduces the average absolute error.")
        if delta.mean()*delta.drop(i).mean()<0:
            st.warning("Leaving out this site reverses the ranking. Check its location and field record before recommending a model.")
        limit = settings["threshold"]
        changed = frame.loc[(frame.Combined>limit)!=(frame.combined_mean>limit),"ID"]
        st.write(f"Above **{limit:g} t/ha/yr**, missed visits change from **{int(before.Missed)}** "
                 f"to **{int(after.Missed)}** and extra visits from **{int(before.Extra)}** to **{int(after.Extra)}**.")
        st.write("Sites where the visit changes · "+(", ".join(changed.astype(str)) or "none"))
        st.write("If missing a high-loss site costs more than an extra visit, would you lower the threshold? Try it in Test.")
    else:
        st.write("A similar ordering of samples cannot establish accurate amounts. Ask the field team to verify "
                 "the sign and units before recommending visits. You can try either assumption in Match.")
    st.warning("This is an exploratory comparison. Check the tracer period and sampled area. The two runs may "
               "also differ in inputs and routing. A smaller error alone cannot confirm past management.")
    st.download_button("Download points, scores and assumptions",lab.export(frame,table,settings),
                       file_name=f"{settings['site']}_{settings['source']}_performance.zip",mime="application/zip")
    finish("Test 6","pages/18_T7_Monte_Carlo.py","Next · Test 7 · Monte Carlo simulations")


def main():
    first,second,third,fourth = lesson_header(
        "Test 6","Model performance evaluation","Does reconstructing the past help us find where soil was lost?",
        "Field evidence and model errors",["Read","Match","Test","Decide"],"📊")
    with first:
        read()
    with second:
        pairs,settings,focus = match()
    with third:
        frame,table,i = test(pairs,settings,focus)
        st.session_state["t6_last_site"] = settings["site"]
        st.session_state["t6_analysis_"+settings["site"]] = dict(
            settings=settings.copy(), points=frame.copy())
    with fourth:
        decide(frame,table,i,settings)


if __name__ == "__main__":
    main()
