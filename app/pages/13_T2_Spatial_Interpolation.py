"""Test 2 · Interpolate field measurements or practise with a Test 1 plan."""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.spatial import QhullError

from ui import ROOT, list_sites
from lesson_ui import lesson_header, predict, finish
from field_viewer import viewer
from iMPACTools import interpolation_lab as lab
import interpolation_experiment as experiment


@st.cache_data(max_entries=6,show_spinner="Checking coordinates…")
def records(site,path,plan,mode,version):
    return experiment.load(ROOT/"Case_studies"/site,path,plan,mode)


@st.cache_data(max_entries=10,show_spinner="Mapping and hiding each sample in turn…")
def calculate(site,path,plan,mode,version,power,model,scale):
    return experiment.compare(records(site,path,plan,mode,version),power,model,scale)


@st.fragment
def read():
    st.subheader("Which neighbour matters more?",anchor=False)
    st.write("Two samples 40 m apart have values of 2 and 8. Move the purple diamond to estimate "
             "a value between them. The thicker line shows which sample has more influence.")
    a,b = st.columns(2)
    distance = a.slider("Distance from A (m)",5,35,10,1)
    power = b.slider("Distance power in this example",0.,5.,2.,.5)
    fig,weights,estimate = experiment.neighbours(power,distance)
    st.plotly_chart(fig,config={"staticPlot":True})
    st.write(f"A contributes **{weights[0]:.1%}** and B contributes **{weights[1]:.1%}**. "
             f"The estimate is **{estimate:.2f}**.")
    predict("At the midpoint, what happens when you raise the power?",
            {"The estimate moves towards 2":"Both samples are now 20 m away.",
             "It stays at 5":"","The estimate moves towards 8":"Distance sets the weights, not the sample value."},
            "It stays at 5","Equal distances give equal weights. Move back towards A and try again.","t2_guess")
    st.caption("This is inverse distance weighting (IDW). The two example values and controls stay here. "
               "The orchard experiment starts with power 2.")


def inputs():
    sites = list_sites("soil/K_factor.xlsx")
    previous = st.session_state.get("t1_last_site",sites[0])
    site = st.selectbox("Orchard",sites,index=sites.index(previous) if previous in sites else 0,
                        format_func=lambda x: {"Montefrio":"Montefrío","SantaCruz":"Santa Cruz"}.get(x,x))
    saved = st.session_state.get("t1_plan_"+site)
    options = {}
    if saved is not None:
        frame,settings = saved
        options[f"Test 1 · {settings['method']} · {len(frame)} sites · elevation"] = None
    supplied = ROOT/"Case_studies"/site/"soil"/"K_factor.xlsx"
    options["Supplied measurements · soil erodibility K"] = supplied
    for book in sorted((ROOT/"iMPACT-Test"/"results").glob(site+"_Sampling_*/measurements.xlsx")):
        options[book.parent.name] = book
    source = st.selectbox("Sample locations and values",list(options),key="t2_source_"+site)
    path = options[source]
    plan,design = saved if path is None else (None,None)
    if path is None:
        mode = lab.DEMO
        st.info(f"Using your Test 1 plan from draw {design['seed']}. We read elevation at those locations "
                "from the terrain map. Your field sheet stays blank.")
    elif path == supplied:
        mode = lab.FIELD
        st.caption("These measured K values have their own sampling locations. A new plan cannot move the observations.")
    else:
        mode = st.radio("Use the first worksheet", [lab.DEMO,lab.FIELD],horizontal=True,key=str(path))
        st.caption("Practice uses terrain elevation even if Z is filled. Measured Z uses complete rows in the original units.")
    with st.expander("Bring a plan from Test 1"):
        st.write("Choose a design in Test 1 and follow the link back in the same tab. "
                 "For a local workbook, extract the plan ZIP into iMPACT-Test/results, "
                 "keep the orchard coordinates and fill Z with one measured property.")
        st.page_link("pages/12_T1_Soil_Sampling.py",label="Test 1 · Choose sampling locations")
    args = site,path,plan,mode,path.stat().st_mtime_ns if path else None
    data = records(*args)
    units = "m" if mode == lab.DEMO else ("K" if path == supplied else "Z")
    digits = 2 if mode == lab.DEMO else 5
    st.write(f"**{len(data.frame)} usable sites** · {data.grid['crs']} · "
             f"**{data.hull.mean():.1%}** of the catchment lies inside the polygon enclosing the samples.")
    if not data.frame.inside.all():
        st.caption(f"{(~data.frame.inside).sum()} sites outside the catchment mask help estimate boundary values.")
    return data,args,design,units,digits,source


DESCRIPTIONS = {
    "Nearest":"Use the closest sample. Look for sudden jumps between patches.",
    "Linear":"Join samples with flat triangles. Beyond their outer boundary the map stays blank.",
    "Cubic":"Use a smooth surface across the triangles. Values can exceed the sample range.",
    "IDW":"Average the samples with more weight on closer sites. Raise the power to favour the nearest sites.",
    "Kriging":"Use a model of how similarity changes with distance, accounting for the spacing of the samples."
}


def mapping(data,args,units,digits):
    method = st.radio("Map method",lab.NAMES,index=3,horizontal=True)
    st.write(DESCRIPTIONS[method])
    power = st.slider("IDW power",.5,10.,2.,.5)
    with st.expander("Adjust ordinary kriging"):
        model = st.selectbox("Variogram shape",list(lab.MODELS))
        scale = st.slider("Distance scale (m)",10,1000,150,10)
        st.caption("The scale controls how quickly similarity fades. The model assumes no abrupt variation "
                   "at very short distances. These are settings to test, not a fit to field observations.")
    result = calculate(*args,power,model,scale)
    layer = result["maps"][method]
    coverage = result["scores"].loc[method,"Map coverage (%)"]
    st.write(f"**{method} covers {coverage:.1f}%** of the catchment. Click a location to compare all five estimates.")
    ids = np.flatnonzero(data.valid)
    key, chart = "t2_cell_"+data.site,"t2_view_"+data.site
    rank = key+"_number"
    if key not in st.session_state:
        st.session_state[key] = int(ids[len(ids)//2])
    def pick():
        i = st.session_state[chart].picked
        if isinstance(i,int) and 0 <= i < data.valid.size and data.valid.flat[i]:
            st.session_state[key] = i
    a,b = st.columns(2)
    if a.button("Inspect the centre of the sample network"):
        centre = data.points.mean(axis=0)
        st.session_state[key] = int(ids[np.argmin((data.xi[0]-centre[0])**2+(data.xi[1]-centre[1])**2)])
    if b.button("Inspect an outer gap",disabled=bool(data.hull.all())):
        st.session_state[key] = int(ids[np.flatnonzero(~data.hull)[0]])
    cell = st.session_state[key]
    viewer(data=experiment.layer(data,layer,units,digits,cell),key=chart,on_picked_change=pick)
    st.caption("Dark dots are samples. The pink ring starts at the middle cell in row order. "
               "All maps share the sample colour range. Values beyond it keep their actual numbers below.")
    pos = int(np.searchsorted(ids,cell))
    st.session_state[rank] = pos+1
    def move():
        st.session_state[key] = int(ids[st.session_state[rank]-1])
    st.number_input("Catchment cell in row order",1,len(ids),key=rank,on_change=move)
    r,c = np.unravel_index(cell,data.valid.shape)
    location = "inside" if data.hull[pos] else "outside"
    st.write(f"Row **{r}**, column **{c}** · {location} the sample polygon. "
             + ("Treat estimates here as extrapolations." if not data.hull[pos] else "Compare how much the methods differ."))
    values = {name:z.flat[cell] for name,z in result["maps"].items()}
    text = [f"**{name}** "+(f"{v:.{digits}f}" if np.isfinite(v) else "—") for name,v in values.items()]
    st.write(f"Estimates ({units}) · "+"　".join(text))
    if data.mode == lab.DEMO:
        st.caption(f"Terrain elevation here is {data.dem.flat[cell]:.2f} m.")
    if np.nanmin(layer)<0 and units=="K":
        st.warning("This surface predicts negative K in some cells. Inspect those locations before using it in RUSLE.")
    return result,method


def test(data,result,units,digits,tag,method):
    st.subheader("Can you predict a missing sample?",anchor=False)
    table,scores = result["predictions"],result["scores"]
    st.write("Each site takes a turn being left out. The five methods use only the remaining values to predict it. "
             "Try a boundary site as well as an interior one.")
    common = np.flatnonzero(table.Common)
    labels = [f"{i+1} · {row.ID}" + ("" if row.Common else " · partial coverage")
              for i,row in table.iterrows()]
    chosen = st.selectbox("Hide one sample",labels,index=int(common[0]) if common.size else 0,key=tag+"_site")
    i = labels.index(chosen)
    row = table.iloc[i]
    values = row[lab.NAMES].astype(float)
    point = data.frame.iloc[i]
    spatial = go.Figure(go.Heatmap(z=data.dem,colorscale="Greys",opacity=.35,
                                  showscale=False,hoverinfo="skip"))
    others = data.frame.drop(index=i)
    spatial.add_scatter(x=others.col,y=others.row,mode="markers",text=others.ID,
                        marker=dict(color="#159681",size=8,line=dict(color="white",width=1)),
                        hovertemplate="Used · %{text}<extra></extra>")
    spatial.add_scatter(x=[point.col],y=[point.row],mode="markers",
                        marker=dict(color="#f84871",symbol="circle-open",size=16,line=dict(width=3)),
                        hovertemplate="Hidden site<extra></extra>")
    spatial.update_xaxes(visible=False)
    spatial.update_yaxes(visible=False,autorange="reversed",scaleanchor="x")
    spatial.update_layout(height=250,showlegend=False,margin=dict(l=0,t=0,b=0,r=0))
    st.plotly_chart(spatial,config={"displayModeBar":False})
    st.caption(f"The ring marks the hidden site. Green dots are the remaining samples. "
               f"X {point.X:,.1f} m · Y {point.Y:,.1f} m. A dash means the method cannot estimate the hidden site.")
    report = pd.DataFrame({f"Prediction ({units})":values})
    reveal = st.checkbox("Reveal the known value and errors",key=f"{tag}_reveal_{i}")
    if reveal:
        report["Prediction − known"] = values-row.Observed
        closest = abs(report["Prediction − known"]).idxmin()
        st.write(f"The known value is **{row.Observed:.{digits}f} {units}**. "
                 f"**{closest}** is closest here. Does it also do well across sites?")
    if reveal:
        with st.expander("Compare predictions with known values across sites"):
            selected = st.selectbox("Inspect a method",lab.NAMES,index=lab.NAMES.index(method))
            valid = table[selected].notna()
            x,y = table.Observed[valid],table[selected][valid]
            low,high = min(x.min(),y.min()),max(x.max(),y.max())
            chart = go.Figure(go.Scatter(x=[low,high],y=[low,high],mode="lines",
                                         line=dict(color="gray",dash="dash"),hoverinfo="skip"))
            chart.add_scatter(x=x,y=y,mode="markers",text=table.ID[valid],
                              marker=dict(color="#159681",size=9),
                              hovertemplate="%{text} · known %{x:.6g} · estimated %{y:.6g}<extra></extra>")
            if valid.iloc[i]:
                chart.add_scatter(x=[row.Observed],y=[row[selected]],mode="markers",
                                  marker=dict(symbol="circle-open",color="#f84871",size=17,line=dict(width=2)))
            chart.update_layout(xaxis_title=f"Known ({units})",yaxis_title=f"Predicted ({units})",
                                height=330,showlegend=False,margin=dict(l=5,t=10,b=5,r=15))
            st.plotly_chart(chart)
            st.caption(f"All {valid.sum()} successful predictions for {selected}. Points above the dashed line "
                       "are overestimates. The ring marks your site when a prediction exists.")
    st.dataframe(report.round(digits+1))
    if not row.Common:
        st.info("Removing this point leaves it outside the remaining sample polygon. "
                "We exclude it from the comparison shared by all methods.")
    st.subheader("Check the same sites for every method",anchor=False)
    st.write(f"All five methods could predict **{len(common)} of {len(table)}** hidden points. "
             "MAE averages absolute errors. RMSE gives large errors more weight. Both use the sample units.")
    st.dataframe(scores[["Predicted","MAE","RMSE","Map coverage (%)"]].round(
        {"MAE":digits+1,"RMSE":digits+1,"Map coverage (%)":1}))
    st.caption("Predicted counts all successful omissions per method. Errors use only the shared sites. "
               "Coverage refers to the full map with all samples restored.")
    if not common.size:
        st.warning("There are no shared sites. Try adding interior points in Test 1 before ranking methods.")
    if data.mode == lab.DEMO and "Cell RMSE (m)" in scores:
        st.subheader("What happens between samples?",anchor=False)
        st.write(f"The full terrain map lets us check **{int(scores['Unsampled cells'].iloc[0]):,} unsampled cells** "
                 "where all five methods give an estimate. Test 1 compared plans with IDW. "
                 "Here we keep one plan and change the mapping method.")
        st.bar_chart(scores[["Cell RMSE (m)"]],horizontal=True,color="#168879",height=230)
        best = scores["Cell RMSE (m)"].idxmin()
        st.caption(f"Lowest cell RMSE · {best} · {scores.loc[best,'Cell RMSE (m)']:.2f} m. "
                   "This exercise tests elevation reconstruction. Soil properties can vary differently.")


def decide(data,result,method,design,source,units,digits):
    st.subheader("Which map would you use?",anchor=False)
    st.write(f"**{data.site} · {source} · {method}**")
    scores = result["scores"]
    full = st.toggle("I need an estimate for every catchment cell",value=True)
    candidates = scores.loc[scores["Map coverage (%)"]==100] if full else scores
    coverage = scores.loc[method,"Map coverage (%)"]
    if full and coverage<100:
        st.warning(f"{method} covers {coverage:.1f}%. Switch methods in Map or collect samples near the boundary.")
    if candidates.RMSE.notna().any():
        best = candidates.RMSE.idxmin()
        st.write(f"Among the eligible maps, **{best}** has the lowest RMSE on the shared hidden sites "
                 f"(**{candidates.loc[best,'RMSE']:.{digits+1}f} {units}**).")
    st.write("Identify one place where you would take another sample. Would it extend the area surrounded "
             "by observations or help explain a large error inside it?")
    st.caption("Even a complete map can be uncertain near the edge. Repeatedly adjusting settings against "
               "the same hidden sites can make performance look too optimistic.")
    with st.expander("Save the comparison"):
        st.write("The ZIP contains five GeoTIFFs, settings, held-out predictions and scores. "
                 "Missing estimates stay blank. The summary records the method selected in Map. "
                 "Extract into iMPACT-Test/results for local notebook use.")
        if data.mode == lab.DEMO:
            st.info("Practice maps contain elevation in metres. Keep them separate from soil erodibility maps.")
        if st.checkbox("Prepare the download"):
            name,buf = experiment.package(result,method,design)
            st.download_button("Download maps and checks",buf,file_name=name,mime="application/zip")
    finish("Test 2","pages/14_T3_Interpolation_Uncertainty.py","Next · Test 3 · Explore interpolation uncertainty")


def main():
    first,second,third,fourth = lesson_header(
        "Test 2","Map between soil samples",
        "Your samples tell you what happens at a few locations. How far can you trust a map between them?",
        "Spatial interpolation",["Read","Map","Test","Decide"],"🧩")
    with first:
        read()
    with second:
        st.subheader("Start from a sampling plan or field measurements",anchor=False)
        try:
            data,args,design,units,digits,source = inputs()
            result,method = mapping(data,args,units,digits)
        except (ValueError,OSError,KeyError,QhullError,np.linalg.LinAlgError) as exc:
            st.error(f"Check the selected data and settings. {exc}")
            return
        st.session_state["t2_last_site"] = data.site
        st.session_state["t2_run_"+data.site] = dict(
            data=data, source=source, design=design, units=units, method=method,
            settings=result["settings"], reference=result["maps"][method],
            predictions=result["predictions"][method].to_numpy(),
            cell=st.session_state["t2_cell_"+data.site])
    with third:
        test(data,result,units,digits,f"t2_{source}_{data.site}_{data.mode}_{design}",method)
    with fourth:
        decide(data,result,method,design,source,units,digits)


if __name__ == "__main__":
    main()
