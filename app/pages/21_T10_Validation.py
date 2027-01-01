"""Test 10 · Reserve the east, make a forecast and check it against evidence."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lesson_ui import finish, lesson_header, predict
from ui import ROOT, list_sites
import validation_experiment as lab


@st.fragment
def read():
    st.subheader("Can you cover every point and still give poor advice?",anchor=False)
    st.write("A grower needs useful limits, not just a single estimate. Try five invented predictions. "
             "Keep their centres fixed and widen the bands until they include every cross.")
    radius = st.slider("Extend each side by (t/ha/yr)",0,25,5)
    y = np.array([3,14,9,21,24])
    p = np.array([6,8,10,14,16])
    x = list("ABCDE")
    fig = go.Figure()
    fig.add_scatter(x=x,y=p,mode="markers",name="Estimate",marker=dict(size=10,color="#159681"),
                    error_y=dict(type="constant",value=radius,thickness=5,color="#70bdb5"))
    fig.add_scatter(x=x,y=y,mode="markers",name="Target",marker=dict(size=11,symbol="x",color="#df8732"))
    fig.update_layout(height=260,margin=dict(l=5,t=5,r=5,b=5),legend_orientation="h",
                      yaxis_title="Net loss (t/ha/yr)",yaxis_range=[-21,43])
    st.plotly_chart(fig)
    st.write(f"**{(abs(y-p)<=radius).sum()} of 5** covered · width **{2*radius} t/ha/yr**. "
             "The predictions have not moved.")
    predict("Two intervals cover all five targets. Which is more precise?",
            {"The narrower one":"","The wider one":"Both have the same coverage. Compare their widths."},
            "The narrower one","Judge coverage and width together. A wide interval can hide a poor forecast.",
            "t10_guess")
    st.caption("In Plan, choose a forecast before revealing the east. "
               "The examples here have no effect on the validation.")


def choose():
    saved = st.session_state.get("t9_frozen")
    sites = list_sites("topo/LS_factor.tif")
    site = st.selectbox("Orchard",sites,index=sites.index(saved["site"]) if saved else 0)
    if saved and saved["site"]!=site:
        st.caption(f"The frozen run belongs to {saved['site']}. Switch back to use it.")
        saved = None
    if saved:
        sources = (["Frozen field fits"] if saved["tracer"] else []) + ["Frozen practice fits"]
        if not saved["tracer"]:
            st.info("Your frozen run contains practice fits only. Choose a tracer sign hypothesis in "
                    "Test 9 and freeze again to validate field solutions.")
    else:
        sources = ["Practice example","Field example"]
        st.info("No frozen Test 9 run for this orchard. The example uses the Test 9 reference and a 5% allowance.")
    mode = st.radio("Calibration to validate",sources,horizontal=True)
    st.page_link("pages/20_T9_Calibration.py",label="Review or freeze fits in Test 9")
    real = "field" in mode.lower()
    tracer = sign = None
    if real:
        if saved:
            tracer,sign = saved["tracer"],saved["sign"]
        else:
            tracer = st.radio("Tracer",[s for s in ["Pu","Cs"] if
                               (ROOT/"Case_studies"/site/"soil_loss"/f"SL_{s}.xlsx").exists()],horizontal=True)
            label = st.radio("Assume positive Z represents",["Loss","Gain"],index=None,horizontal=True)
            if not label:
                st.info("Select a sign hypothesis to build the field example. Check the original sign and units "
                        "independently of the scores.")
                return None
            sign = 1 if label=="Loss" else -1
        st.write(f"**{tracer} · positive Z means {'loss' if sign==1 else 'gain'}**. "
                 "Field rates are conditional on this sign and on Z being in t/ha/yr.")
    else:
        st.write("**Practice** · simulated gross losses at real sampling locations. These are not field measurements.")
    try:
        data = lab.load(site,tracer,sign,saved["payload"] if saved else None)
    except (ValueError,KeyError,OSError) as exc:
        st.error(f"Cannot reproduce this calibration. Restore the original maps or freeze again in Test 9. {exc}")
        return None
    meta = data.settings if real else data.meta
    st.write(f"**{data.west.sum()} western sites** for calibration · **{(~data.west).sum()} eastern sites** "
             f"reserved · **{meta['allowance_pct']:g}%** western error allowance.")
    st.caption(f"{meta['scenario']} · {meta['ensemble']}")
    return site,mode,real,tracer,sign,data,meta


def plan(source):
    site,mode,real,tracer,sign,data,meta = source
    st.subheader("Who gets a vote?",anchor=False)
    if real:
        pool = data.rows.loc[data.rows.accepted]
        st.write(f"**{len(pool):,} accepted sets** from **{pool.model.nunique()} of 16 formulations**. "
                 "Several parameter sets can fit the west almost equally well.")
        groups = lab.field.GROUPS+lab.field.MODELS
        hints = {"West best":"Use the single set with the lowest western error.",
                 "Equal sets":"Each accepted set gets one vote. A formulation with more sets has more influence.",
                 "Equal models":"Split weight equally across accepted formulations, then across their accepted sets.",
                 "All 16":"Use the best western set from every formulation, including those outside the allowance."}
    else:
        groups = lab.practice.GROUPS+lab.practice.MODELS
        hints = {"West best":"Use the formulation with the lowest western error.",
                 "Accepted":"Weight each formulation inside the western error allowance equally.",
                 "All eight":"Weight all eight water formulations equally."}
    group = st.selectbox("Forecast rule",groups,index=1)
    st.caption(hints.get(group,"Use this formulation alone with its best western fit."))
    level = st.select_slider("Central predictive interval (%)",[50,70,80,90,95,99],value=90)
    frozen,forecast = lab.forecast(data,real,level)
    with st.expander("Check the weights and uncertainty assumptions"):
        if real:
            weights = lab.field.weights(data)
            table = data.rows.assign(selected_weight=weights[group],sets_weight=weights["Equal sets"],
                                     models_weight=weights["Equal models"])
            st.dataframe(table.groupby("model").agg(accepted=("accepted","sum"),chosen=("selected_weight","sum"),
                         equal_sets=("sets_weight","sum"),equal_models=("models_weight","sum")).round(4))
            st.write("For each solution, add its centred western residuals to its eastern predictions. "
                     "Take weighted quantiles across the resulting values. This assumes western errors travel east.")
        else:
            st.write("Members · "+", ".join(lab.practice.MODELS[i] for i in frozen.members[group]))
            st.write("The practice experiment resamples western sites 3,000 times, fits cover again "
                     "and adds centred relative errors. Loss cannot fall below zero.")
        st.caption("The central interval excludes equal tails. It describes uncertainty under these assumptions. "
                   "It cannot account for every missing process or a change in management.")
    key = f"t10_first_{site}_{tracer or 'practice'}"
    record = dict(site=site,source=mode,tracer=tracer or "practice",sign=sign,rule=group,level=level,
                  allowance=meta["allowance_pct"],ensemble=meta["ensemble"])
    first = st.session_state.get(key)
    if not first:
        st.write("Inspect the predictions in Test. Before revealing the targets, decide how many sites you expect "
                 "the interval to cover.")
    else:
        st.info(f"First reveal this session · {first['rule']} · {first['level']}% interval · "
                f"{first['allowance']:g}% allowance. Further comparisons on these sites are exploratory.")
    return frozen,forecast,group,level,key,record


def plot_intervals(frame,real,selected):
    fig = go.Figure()
    for lo,hi,name,width,color in [
        ("low","high","Predictive interval",10,"#97cbc6"),
        ("solution_low","solution_high","Solution interval" if real else "Model range",4,"#126b70")]:
        xs,ys = [],[]
        for _,r in frame.iterrows():
            xs += [r[lo],r[hi],None]
            ys += [str(r.ID),str(r.ID),None]
        fig.add_scatter(x=xs,y=ys,name=name,mode="lines",line=dict(width=width,color=color),hoverinfo="skip")
    ids = frame.ID.astype(str)
    fig.add_scatter(x=frame.prediction,y=ids,mode="markers",name="Mean",
                    marker=dict(size=9,color="#4560b2",line=dict(color="white",width=1)))
    if "target" in frame:
        fig.add_scatter(x=frame.target,y=ids,mode="markers",name="Target",
                        marker=dict(symbol="x",size=11,color="#ea812b"))
    row = frame.loc[ids==selected].iloc[0]
    fig.add_scatter(x=[row.prediction],y=[selected],mode="markers",showlegend=False,hoverinfo="skip",
                    marker=dict(symbol="circle-open",size=18,color="#ed4474",line=dict(width=2)))
    fig.add_vline(x=0,line_dash="dot",line_color="#888")
    fig.update_layout(height=220+35*len(frame),margin=dict(l=5,r=8,t=6,b=6),legend_orientation="h",
                      yaxis=dict(type="category",autorange="reversed"),xaxis_title="Soil loss (t/ha/yr)")
    st.plotly_chart(fig)
    st.write(f"**{selected}** · mean **{row.prediction:+.2f}** · predictive interval "
             f"**{row.low:+.2f} to {row.high:+.2f} t/ha/yr**.")
    if real:
        st.caption(f"Central interval across solutions alone · {row.solution_low:+.2f} to {row.solution_high:+.2f}. "
                   f"Share predicting soil gain with residuals · {row.gain_pct:.1f}%.")
    else:
        st.caption(f"Fitted models alone span {row.solution_low:.2f} to {row.solution_high:.2f} t/ha/yr.")
    if "target" in frame:
        st.write(f"Target **{row.target:+.2f}** · prediction minus target **{row.error:+.2f} t/ha/yr** · "
                 + ("inside the interval." if row.covered else "outside the interval."))


def test(source,settings):
    _,_,real,_,_,data,_ = source
    frozen,forecast,group,level,key,record = settings
    st.subheader("Did the western fits travel east?",anchor=False)
    st.write(f"**{group} · {level}% interval**. The wider stroke includes western prediction errors. "
             "The thin stroke uses fitted solutions alone. The ring marks the selected prediction.")
    frame = forecast.loc[forecast.forecast==group].reset_index(drop=True)
    selected = st.selectbox("Eastern location",frame.ID.astype(str).tolist())
    with st.expander("Locate this site relative to the calibration points"):
        points = data.points if real else data.sample
        fig = go.Figure()
        for subset,name,color,symbol in [(data.west,"West","#159681","circle"),
                                        (~data.west,"East","#df8732","diamond")]:
            p = points.loc[subset]
            fig.add_scatter(x=p.col,y=p.row,text=p.ID.astype(str),mode="markers",name=name,
                            marker=dict(size=10,color=color,symbol=symbol),hovertemplate="%{text}<extra></extra>")
        p = frame.loc[frame.ID.astype(str)==selected]
        fig.add_scatter(x=p.col,y=p.row,mode="markers",showlegend=False,hoverinfo="skip",
                        marker=dict(symbol="circle-open",size=20,color="#ed4474",line=dict(width=2)))
        fig.update_layout(height=290,margin=dict(t=8,l=4,b=4,r=4),legend_orientation="h",
                          yaxis=dict(autorange="reversed",scaleanchor="x"),xaxis_title="Grid column",yaxis_title="Row")
        st.plotly_chart(fig)
        st.caption("Nearby sites across the split may still share soil and terrain properties.")
    first = st.session_state.get(key)
    reveal = False
    if not first:
        st.caption("Revealing records your rule and interval for this orchard and target in this session. "
                   "If you have seen these targets before, treat the exercise as exploratory.")
        reveal = st.button("Record my forecast and reveal the east",type="primary")
    result = None
    if first or reveal:
        result = lab.evaluate(frozen,real,level)
        frame = result.detail.loc[result.detail.forecast==group].reset_index(drop=True)
        s = result.table.loc[group]
        if reveal:
            st.session_state[key] = dict(record,east_RMSE=s.east_RMSE,hits=int(s.covered),width=s.width)
        st.write(f"**{int(s.covered)} of {len(frame)} covered** · mean width **{s.width:.2f} t/ha/yr**.")
        st.write(f"Root mean square error · west **{s.west_RMSE:.2f}** · east **{s.east_RMSE:.2f} t/ha/yr**.")
    plot_intervals(frame,real,selected)
    if result is None:
        st.caption("Targets and scores stay hidden until you reveal the east.")
    else:
        with st.expander("Check each prediction"):
            st.dataframe(frame.round(3),hide_index=True)
    return result


def decide(source,settings,result):
    site,_,real,_,_,_,_ = source
    _,_,group,level,key,record = settings
    st.subheader("What would you tell the grower?",anchor=False)
    if result is None:
        st.info("Choose the rule in Plan, then reveal the eastern targets in Test to compare forecasts.")
        return
    first = st.session_state[key]
    st.write(f"First reveal · **{first['rule']}** at **{first['level']}%** · eastern RMSE "
             f"**{first['east_RMSE']:.2f} t/ha/yr**, **{first['hits']}** hits, mean width **{first['width']:.2f} t/ha/yr**.")
    names = list(lab.field.GROUPS if real else lab.practice.GROUPS)
    if group not in names:
        names.append(group)
    rows = result.table.loc[names]
    fig = go.Figure()
    for name,row in rows.iterrows():
        fig.add_scatter(x=[row.width],y=[row.coverage_pct],mode="markers",name=name,
                        marker=dict(size=14 if name==group else 10,symbol="diamond" if name==group else "circle"),
                        hovertemplate="Width %{x:.2f} · coverage %{y:.1f}%")
    fig.add_hline(y=level,line_dash="dash",line_color="#999")
    fig.update_layout(height=325,margin=dict(l=5,r=12,t=8,b=5),legend_orientation="h",
                      xaxis_title="Mean width (t/ha/yr)",yaxis_title="Covered (%)",yaxis_range=[-5,106])
    st.plotly_chart(fig)
    st.write(f"The dashed line is the requested **{level}%** level. The diamond is **{group}**. "
             "Several forecasts may coincide. Small samples make coverage jump with each miss.")
    st.dataframe(rows[["east_RMSE","covered","coverage_pct","width","interval_score"]].round(2))
    st.caption("Lower interval scores reward narrow intervals and penalise missed targets according to their "
               "distance outside the limits. Compare scores at the same requested level.")
    if real:
        pool = result.candidates.loc[result.candidates.accepted]
        st.write(f"Among **{len(pool):,}** accepted sets, western RMSE spans **{pool.RMSE.min():.2f}–"
                 f"{pool.RMSE.max():.2f}** and eastern RMSE **{pool.east_RMSE.min():.2f}–"
                 f"{pool.east_RMSE.max():.2f} t/ha/yr**.")
        with st.expander("Do equally good western fits make similar eastern errors?"):
            fig = go.Figure()
            for law,symbol in [("Linear","circle"),("Quadratic","x")]:
                p = pool.loc[pool.model.str.endswith(law)]
                if not p.empty:
                    fig.add_scatter(x=p.RMSE,y=p.east_RMSE,text=p.model,mode="markers",name=law,
                                    marker=dict(symbol=symbol),hovertemplate="%{text} · %{x:.2f} → %{y:.2f}<extra></extra>")
            fig.update_layout(height=310,margin=dict(t=10,r=10,l=5,b=5),legend_orientation="h",
                              xaxis_title="Western RMSE",yaxis_title="Eastern RMSE")
            st.plotly_chart(fig)
            st.dataframe(pool[["model","C","TC0","k","RMSE","east_RMSE","east_bias"]].round(3))
        st.caption("The test concerns signed local redistribution under the chosen tracer hypothesis. "
                   "Outlet sediment yield still needs independent outlet data.")
    else:
        with st.expander("Would a different spatial split change the conclusion?"):
            st.write("This follow-up exercise holds out one strip at a time and refits C on the other two. "
                     "The original frozen fits stay unchanged.")
            folds = result.folds
            errors = folds[["Training best","Accepted","All eight"]].sub(folds.target,axis=0)
            st.dataframe(np.sqrt(errors.pow(2).groupby(folds.zone).mean()).round(2))
            st.caption("RMSE by held-out strip in t/ha/yr. These targets are simulated.")
    with st.expander("Compare every individual formulation and mixture"):
        st.dataframe(result.table.round(3))
    st.warning("If eastern errors guide a new fit or a change of rule, use fresh observations for independent "
               "validation. This split tests transfer within one orchard, with the original input maps.")
    st.write("Would you trust this rule for a new hillside? Name one missed site or a wide interval "
             "that would change your advice.")
    audit = {**record,**{"first_"+k:v for k,v in first.items()}}
    st.download_button("Download scores, predictions and first choice",lab.archive(result,real,level,audit),
                       file_name=f"{site}_{record['tracer']}_validation.zip",mime="application/zip")


def main():
    first,second,third,fourth = lesson_header(
        "Test 10","Model validation and predictive uncertainty",
        "Will the models that fitted the west also predict soil loss in the east?",
        "Spatial validation",["Read","Plan","Test","Decide"],"🎯")
    with first:
        read()
    with second:
        source = choose()
        if source:
            settings = plan(source)
    with third:
        if source:
            result = test(source,settings)
        else:
            st.info("Complete the selection in Plan to see the predictions.")
    with fourth:
        if source:
            decide(source,settings,result)
        else:
            st.info("Complete Plan and Test to compare forecasts.")
        finish("Test 10","pages/22_E1_Synthetic_Catchment.py","Next · Explore 1 · Build a synthetic catchment")


if __name__ == "__main__":
    main()
