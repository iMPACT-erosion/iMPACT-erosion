"""Test 4 · Compare field evidence with terrain and the Start 11 soil budget."""
import numpy as np
import streamlit as st

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from field_viewer import viewer
import observations_experiment as lab


@st.cache_data(max_entries=2,show_spinner="Reading field records…")
def orchard(site):
    return lab.obs.load_site(ROOT/"Case_studies"/site)


@st.cache_data(max_entries=8,show_spinner="Matching field sites to Start 11 maps…")
def from_disk(site,source,path,version):
    data = orchard(site)
    return lab.budget.sample_run(ROOT,data,data.tables[source],path)


@st.fragment
def read():
    st.subheader("Can a patch lose soil and still gain it?",anchor=False)
    st.write("On this example patch, runoff removes 12 tonnes per hectare in a year. "
             "Water deposits 8 and tillage brings in another 6. Positive rates mean loss in the model.")
    st.plotly_chart(lab.illustration(),config={"staticPlot":True})
    predict("Which rate would you compare with a field estimate of net redistribution?",
            {"12 · gross loss":"How much of the detached soil is replaced?",
             "4 · net water loss":"What did the plough bring in?",
             "−2 · combined net loss":""},"−2 · combined net loss",
            "The patch gains 2 t/ha/yr. Water alone would suggest a loss. Check the field sign before comparing.",
            "t4_guess")
    st.write("**Pu and Cs** are estimates based on fallout radionuclides (FRN). **Tree mounds** use a "
             "different reference for changes in soil surface height. Keep these records separate. "
             "The spreadsheets call the recorded value **Z**. Its sign and units need independent verification.")


def locate():
    sites = list_sites("soil_loss/SL_Pu.xlsx")
    previous = st.session_state.get("s11_last_site",sites[0])
    a,b = st.columns(2)
    site = a.selectbox("Orchard",sites,index=sites.index(previous),
                       format_func=lambda x: {"Montefrio":"Montefrío","SantaCruz":"Santa Cruz"}.get(x,x))
    data = orchard(site)
    snapshot = st.session_state.get("s11_budget_"+site)
    sources = list(data.tables)
    source = b.selectbox("Field evidence",sources,index=sources.index(snapshot["tracer"]) if snapshot else 0,
                         key=f"t4_{site}_source")
    feature = st.selectbox("Compare Z with",lab.obs.FEATURES)
    limits = {"All":None,"Up to 100":100,"Up to 50":50,"Up to 20":20}
    cutoff = limits[st.radio("Contributing cells (D8)",list(limits),horizontal=True)]
    df = lab.obs.paired(data,source,feature,cutoff)
    records = data.tables[source]
    missing = int((~np.isfinite(records[feature])).sum())
    excluded = len(records)-missing-len(df)
    st.caption(f"{len(df)} of {len(records)} sites inside the catchment remain. "
               f"Missing {feature} values · {missing}. Excluded by the D8 limit · {excluded}. "
               "Lower limits exclude sites with large upslope drainage areas. Each point uses the terrain "
               "value of its grid cell, even when the field estimate represents a larger area.")
    if len(df)<3 or df[feature].nunique()<2 or df.Z.nunique()<2:
        st.warning("Choose another feature or relax the filter to compare at least three varying points.")
        st.stop()
    slope,intercept = np.polyfit(df[feature],df.Z,1)
    df["Fitted"] = slope*df[feature]+intercept
    df["Residual"] = df.Z-df.Fitted
    tag = f"t4_{site}_{source}_{feature}_{cutoff}"
    key,chart = tag+"_id",tag+"_map"
    names = df.ID.astype(str).tolist()
    if st.button("Find the largest departure from the line"):
        st.session_state[key] = names[df.Residual.abs().idxmax()]
    i = names.index(st.session_state.get(key,names[0]))
    def select():
        j = st.session_state[chart].picked
        if isinstance(j,int) and 0<=j<len(names):
            st.session_state[key] = names[j]
    st.write("Click the terrain to select the nearest site. The pink ring follows the same ID in both views.")
    left,right = st.columns(2)
    with left:
        viewer(data=lab.linked(data,df,feature,i),key=chart,on_picked_change=select)
        st.caption("Orange dots exceed the median Z. Navy dots are at or below it. Map colours saturate at the tails.")
    with right:
        st.plotly_chart(lab.scatter(df,feature,"Z",i,feature,"Recorded Z",fit=True))
    selected = st.selectbox("Inspect a field ID",names,key=key)
    row = df.iloc[i]
    st.write(f"**ID {selected}** · {feature} **{row[feature]:.4g}** · recorded Z **{row.Z:.2f}** · "
             f"line estimate **{row.Fitted:.2f}** · residual **{row.Residual:+.2f}**.")
    r,rho = lab.corr(df[feature],df.Z)
    other = df.drop(index=i)
    without = lab.corr(other[feature],other.Z)[0]
    st.write(f"The straight-line correlation is **{r:+.2f}**. Leave out this site and it becomes "
             f"**{without:+.2f}**. A positive residual means Z lies above the line. "
             "It does not tell us whether soil was lost or gained.")
    with st.expander("Compare terrain features and interpolated cells"):
        power = st.slider("IDW power for mapping Z",1.,4.,2.,.5)
        ranking,support,count = lab.associations(data,df,feature,cutoff,power)
        st.write(f"Compare all six features on **{count} common sites**. Pearson measures straight-line "
                 "association. Spearman compares ranks. Neither establishes a cause.")
        st.dataframe(ranking.round(3),hide_index=True)
        st.write("Now interpolate Z using the same sites. All three maps use the same cells inside the sample "
                 "polygon. Thousands of interpolated cells still come from the original observations.")
        st.dataframe(support.round(3),hide_index=True)
    with st.expander("Do neighbouring sites tell a similar story?"):
        k = st.slider("Nearest neighbours",1,min(8,len(df)-2),min(3,len(df)-2))
        variable = st.radio("Check for clustering",["Z","Residual"],horizontal=True)
        fig,stat = lab.pattern(df,k,variable)
        if fig is not None:
            st.plotly_chart(fig)
            st.caption(f"Orange line · Moran’s I = {stat:.3f}. Bars show 299 shuffles of the same values. "
                       "A line on the right suggests similar neighbours. Compare Z with the residuals "
                       "after fitting the line. Use this as a visual check only.")
        else:
            st.caption("There is too little variation to check for clustering.")
    weights = lab.obs.neighbours(df,k)
    settings = dict(site=site,source=source,feature=feature,D8_limit=cutoff,common_sites=count,
                    missing_feature=missing,excluded_by_D8=excluded,
                    power=power,method="IDW, Linear, Nearest",slope=slope,intercept=intercept,R_squared=r*r,
                    neighbours=k,I_Z=lab.moran(df.Z,weights),I_residual=lab.moran(df.Residual,weights),
                    selected_ID=selected)
    return data,df,ranking,support,settings,snapshot


def match(data,df,settings,snapshot):
    site,source = data.site,settings["source"]
    options = {"Start 11 · this session":"live"} if snapshot else {}
    options["Rebuild reference · capacity 20 · storage 25%"] = None
    for path in sorted((ROOT/"iMPACT-Start"/"results").glob(site+"_Sediment_*"),reverse=True):
        if all((path/name).is_file() for name in [*lab.budget.LAYERS.values(),"budget.csv"]):
            options[path.name] = path
    pick = st.selectbox("Start 11 budget",list(options),key="t4_budget_"+site)
    path = options[pick]
    st.page_link("pages/11_S11_Sediment_Yield.py",label="Change water routing or tillage in Start 11")
    if path=="live":
        pairs,info = lab.session_pairs(snapshot,df)
    else:
        version = tuple((path/name).stat().st_mtime_ns for name in [*lab.budget.LAYERS.values(),"budget.csv"]) if path else None
        pairs,info = from_disk(site,source,path,version)
        pairs = pairs.loc[pairs.ID.isin(df.ID)].copy()
    pairs = pairs.set_index("ID").reindex(df.ID).reset_index().dropna(subset=lab.budget.MODELS)
    settings.update(start11=info["run"],model_points=len(pairs),
                    **{k:info[k] for k in ("TC0_t_yr","channel_retention_pct","yield_t_yr","water_source","tillage_source") if k in info})
    st.write(f"**{len(pairs)} of {len(df)}** sites overlap the hillslope maps. Capacity scale "
             f"**{info['TC0_t_yr']:g} t/yr** · channel storage **{info['channel_retention_pct']:g}%** · "
             f"outlet yield **{info['yield_t_yr']:,.1f} t/yr**.")
    st.caption("Outlet yield is a catchment total. The field comparison below uses local rates in t/ha/yr. "
               "Channel storage changes the outlet total after hillslope redistribution.")
    return pairs


def test(data,df,settings,snapshot):
    st.subheader("What happened at your field site?",anchor=False)
    try:
        pairs = match(data,df,settings,snapshot)
    except (OSError,ValueError,KeyError) as exc:
        st.error(f"Check the budget files or select the rebuilt reference. {exc}")
        st.stop()
    i = df.index[df.ID.astype(str)==settings["selected_ID"]][0]
    if i in pairs.index:
        row = pairs.loc[i]
        st.write(f"**ID {row.ID}** · recorded Z **{row.Z:.2f}**. Water removes {row.Gross:.2f} and deposits "
                 f"{row.Deposition:.2f} t/ha/yr. The local balance is")
        a,b,c = st.columns(3)
        a.metric("Net water",f"{row.Water:+.2f}")
        b.metric("Tillage",f"{row.Tillage:+.2f}")
        c.metric("Combined",f"{row.Combined:+.2f}")
        st.caption("All three rates use t/ha/yr. Positive means loss, negative means gain. "
                   "Combined equals net water plus tillage.")
    else:
        st.info("This site lies outside the shared hillslope maps. It stays in the field analysis. "
                "Select another ID in Map to inspect its local balance.")
    model = st.radio("Compare with",lab.budget.MODELS,index=3,horizontal=True)
    assumptions = {"Unverified":0,"Positive Z means loss":1,"Positive Z means gain":-1}
    label = "Unverified"
    if settings["source"] in ("Pu","Cs"):
        st.write("Only try a sign hypothesis if you want to explore what would follow if Z represented "
                 "comparable rates in t/ha/yr. Check units, conversion, period and sampling area independently.")
        label = st.radio("Field sign hypothesis",list(assumptions),horizontal=True,
                         key=f"t4_sign_{data.site}_{settings['source']}")
    else:
        st.info("Tree mounds use a different reference. Explore associations only. No FRN error scores are calculated.")
    sign = assumptions[label]
    settings.update(Z_hypothesis=label,model=model)
    frame,scores = lab.diagnose(pairs,sign,model,settings["neighbours"])
    if len(frame):
        x = "Assumed_FRN" if sign else "Z"
        st.plotly_chart(lab.scatter(frame,x,model,i,"Assumed net loss (t/ha/yr)" if sign else "Recorded Z",
                                    model+" (t/ha/yr)",agreement=bool(sign)))
        if sign:
            st.caption("The dashed line marks agreement. Errors are model minus assumed field loss. "
                       "MAE averages absolute errors. RMSE gives large errors more weight. "
                       "Gross loss and tillage alone are process comparisons.")
        st.dataframe(scores.round(4),hide_index=True)
        st.caption("rho_raw_Z compares ranks with the original Z under every sign hypothesis.")
        with st.expander("Inspect paired field and model values"):
            st.dataframe(frame.round(4),hide_index=True)
    return frame,scores


def decide(df,ranking,support,settings,frame,scores):
    st.subheader("Does adding tillage improve the comparison?",anchor=False)
    if "Delta_abs_error" in frame:
        delta = frame.Delta_abs_error
        st.write(f"Under **{settings['Z_hypothesis']}**, adding tillage changes mean absolute error by "
                 f"**{delta.mean():+.2f} t/ha/yr** across {len(frame)} sites. Negative means closer agreement.")
        selected = frame.ID.astype(str)==settings["selected_ID"]
        if selected.any() and len(frame)>1:
            st.write(f"Without ID **{settings['selected_ID']}**, the change is **{delta[~selected].mean():+.2f} t/ha/yr**. "
                     "Would that alter your conclusion?")
        st.warning("Do not choose the sign that gives the smallest error. A present-day model and a historical "
                   "field estimate may represent different management and rainfall.")
    else:
        st.write("The evidence supports a descriptive comparison. A numerical error requires overlapping sites, "
                 "a comparable tracer rate and an explicit sign hypothesis.")
    st.write("Choose one site that supports your explanation and one that challenges it. What would you ask "
             "the grower about past tillage before judging the model?")
    with st.expander("Save the field analysis"):
        st.caption("The ZIP includes points, terrain associations, spatial support and settings. "
                   "Overlapping sites also include model values and a summary. Recorded Z is preserved.")
        if st.checkbox("Prepare the download"):
            name,buf = lab.archive(df,ranking,support,settings,frame,scores)
            st.download_button("Download field analysis",buf,file_name=name,mime="application/zip")
    finish("Test 4","pages/16_T5_Erosion_History.py","Next · Test 5 · Reconstruct soil erosion history")


def main():
    first,second,third,fourth = lesson_header(
        "Test 4","Read the evidence in the soil",
        "A model predicts erosion. Could a field sample at the same spot show soil gain?",
        "Understanding observed soil erosion",["Read","Map","Test","Decide"],"🔎")
    with first:
        read()
    with second:
        st.subheader("Does terrain explain the field pattern?",anchor=False)
        data,df,ranking,support,settings,snapshot = locate()
    with third:
        frame,scores = test(data,df,settings,snapshot)
        st.session_state["t4_last_site"] = data.site
        st.session_state["t4_analysis_"+data.site] = dict(
            settings=settings.copy(), points=df.copy(), pairs=frame.copy())
    with fourth:
        decide(df,ranking,support,settings,frame,scores)


if __name__ == "__main__":
    main()
