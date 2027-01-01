"""Explore 9 · Which uncertainty deserves another measurement?"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import seasonal_lab as lab
from seasonal_lab import ss, spatial
from lesson_ui import finish, lesson_header, predict

NAMES = {"K":"Soil erodibility", "Cover":"Cover effectiveness", "Strips":"Strip effectiveness",
         "Dummy":"Dummy (noise check)", "TC₀":"Transport capacity", "Depth":"Tillage depth",
         **{"R "+s.lower():s+" erosivity" for s in ss.PERIODS[:4]}}


@st.fragment
def read():
    st.subheader("Which measurement would help the grower?")
    st.write("Imagine a plot losing 100 tonnes each year, with 40 in spring. "
             "Rainfall erosivity can change in one season. Soil erodibility affects all four.")
    predict("If both could rise by 20%, which single increase adds more to annual loss?",
            {"Spring erosivity":"Only the spring contribution changes.", "Soil erodibility":"",
             "They add the same":"Compare 20% of 40 with 20% of 100."},
            "Soil erodibility","A 20% increase adds 20 tonnes across the year or 8 in spring alone.","e9_guess")
    rain = st.slider("Increase in spring erosivity (%)", 0, 80, 20, 5)
    soil = st.slider("Increase in soil erodibility (%)", 0, 40, 20, 5)
    fig = go.Figure(go.Bar(x=["Spring rain only","Soil only"], y=[.4*rain,soil],
                          marker_color=["#2782a4","#cc782b"]))
    fig.update_layout(height=220,yaxis_title="Extra tonnes per year",margin=dict(t=5,b=5))
    st.plotly_chart(fig)
    st.write(f"The rain change adds **{.4*rain:.1f} t/yr**. The soil change adds **{soil} t/yr**. "
             "Can you reverse their order?")
    st.caption("This illustration varies one input at a time. In Vary, all seven inputs change together "
               "and each strategy faces exactly the same draw.")


def detail(scores, key="gross"):
    ranked = scores.drop(index="Dummy").PAWN.dropna().sort_values(ascending=False)
    if ranked.empty:
        st.info("The output is constant across these draws. There is no sensitivity ranking.")
        return
    first, second = ranked.index[:2]
    dummy = scores.at["Dummy","PAWN"]
    st.write(f"**{NAMES[first]}** leads at **{ranked.iloc[0]:.3f}**. "
             f"Next is **{NAMES[second]}** at {ranked.iloc[1]:.3f}. Dummy scores **{dummy:.3f}**.")
    order = scores.sort_values("PAWN")
    fig = go.Figure(go.Bar(x=order.PAWN,y=[NAMES[n] for n in order.index],orientation="h",
                    marker_color=["#d39028" if n=="Dummy" else "#138479" if n==first else "#5584a3"
                                  for n in order.index],
                    error_x=dict(type="data",symmetric=False,array=order.p95-order.PAWN,
                                 arrayminus=order.PAWN-order.p05),hovertemplate="%{y} · %{x:.3f}<extra></extra>"))
    fig.add_vline(x=dummy,line_dash="dot",line_color="#d39028")
    fig.update_layout(height=335,xaxis_title="PAWN score",margin=dict(t=6,b=5,l=5,r=12),
                      xaxis_range=[0,max(.3,order.p95.max()*1.08)])
    st.plotly_chart(fig,key=key)
    if ranked.iloc[0] <= dummy:
        st.warning("The leading input does not clear the noise check. Increase the sample before choosing.")
    elif scores.at[first,"p05"] <= scores.at[second,"p95"]:
        st.info("The two leading resampling ranges overlap. Check whether another sample changes the order.")
    st.caption("Higher scores mean the output distribution changes more when an input is restricted. "
               "The dotted line is a random control. Whiskers span the 5th–95th percentiles of 20 resamples.")
    with st.expander("How SAFE calculates PAWN"):
        st.write("SAFE groups draws by one input at a time and compares the cumulative distribution "
                 "of each group with the overall distribution. The largest vertical gap is the "
                 "Kolmogorov–Smirnov distance. PAWN takes the median across groups. "
                 "A score of 0.3 does not mean 30% of soil loss. Dummy approximates sampling noise.")
        st.dataframe(scores.round(3))


def vary():
    st.subheader("Keep each investment fixed and vary the conditions")
    saved = st.session_state.get("e8_budget")
    linked = saved and st.toggle("Use saved Explore 8 investments", value=True)
    payload = saved["archive"] if linked else None
    data = lab.inputs(payload)
    source = saved["label"] if linked else "Supplied €1,200 example · highest loss"
    st.caption(f"{source}. The selected hectares and prices stay fixed throughout the experiment.")
    plan = st.radio("Mitigation plan",ss.PLANS,index=3,horizontal=True)
    row = data["plans"].loc[plan]
    st.write(f"**{row.ha:.3f} ha** cover **{row.share:.1%}** of untreated loss. "
             f"With the original assumptions, **{row.nominal_t_yr:,.1f} t/yr** remain.")
    with st.expander("Check the original plans and monthly factors"):
        st.dataframe(data["plans"].round(3))
        st.dataframe(data["months"].round(4))
    st.write("Try narrowing the uncertainty in K. Does the same factor still lead?")
    with st.form("e9_design"):
        left,right = st.columns(2)
        rain = left.slider("Seasonal erosivity R (±%)",5,60,25,5)
        soil = right.slider("Soil erodibility K (±%)",5,40,15,5)
        delivery = st.slider("Minimum share of planned effectiveness delivered (%)",0,95,40,5)
        st.caption("Each season has its own rain multiplier. K applies all year. Cover and strips "
                   "each deliver between this minimum and 100% of their planned effect. "
                   "All inputs are sampled independently and uniformly.")
        left,right = st.columns(2)
        draws = left.selectbox("Paired draws",[300,400,500,600,700,800,900,1000,2000,3000],index=7)
        seed = right.selectbox("Random seed",[7,42,91],index=1)
        bins = st.slider("PAWN bins",5,12,8)
        st.form_submit_button("Apply assumptions",type="primary")
    design = dict(draws=draws,seed=seed,rain=rain,soil=soil,delivery=delivery,bins=bins)
    run = lab.experiment(data,design)
    period = st.selectbox("Period to examine",ss.PERIODS,index=4)
    st.write(f"**{plan} · {period}** · median gross loss **{run.runs[plan][period].median():,.1f} tonnes** "
             f"across **{draws:,}** draws.")
    detail(run.scores.xs((plan,period),level=("plan","period")))
    return data, payload, source, plan, design, run


def matrix(frame):
    fig = go.Figure(go.Heatmap(z=frame.to_numpy(),x=frame.columns,y=frame.index,colorscale="YlGnBu",
                    zmin=0,zmax=max(.5,frame.max().max()),hoverongaps=False,
                    hovertemplate="%{y} · %{x} · %{z:.3f}<extra></extra>"))
    fig.update_layout(height=max(265,30*len(frame)+115), margin=dict(t=6,l=5,r=5,b=5),
                      yaxis_autorange="reversed",xaxis_tickangle=-55)
    st.plotly_chart(fig)
    st.caption("Darker cells indicate greater sensitivity. Blank rows have constant output.")
    with st.expander("Read exact scores"):
        st.dataframe(frame.round(3))


def test(data,plan,design,run):
    st.subheader("Would the same measurement help in every season?")
    question = st.radio("Compare PAWN scores",["Seasons","Annual loss","Annual savings"],horizontal=True)
    if question=="Seasons":
        frame = run.scores.loc[plan].PAWN.unstack().reindex(ss.PERIODS)
        st.write(f"**{plan}** · winter includes December, January and February. "
                 "Look for rain from an unrelated season scoring close to Dummy.")
    elif question=="Annual loss":
        frame = run.scores.xs("Annual",level="period").PAWN.unstack().reindex(ss.PLANS)
        st.write("Compare the untreated orchard with each investment. Cover and strips have no effect on untreated land.")
    else:
        frame = run.avoided.PAWN.unstack().reindex(ss.PLANS[1:])
        st.write("Savings are untreated loss minus treated loss in each paired draw. "
                 "Inputs shared by both can have less influence on this difference.")
    frame = frame[ss.FACTORS+["Dummy"]]
    matrix(frame)
    st.write(" · ".join(f"**{name}** {NAMES[row.idxmax()] if row.notna().any() else 'constant'}"
                        for name,row in frame[ss.FACTORS].iterrows()))
    st.subheader("Does the annual ranking survive a new sample?")
    checks = lab.stability(data,design,plan)
    counts = checks["first"].value_counts()
    st.write(f"For **{plan}**, **{NAMES[counts.index[0]]}** ranks first in **{counts.iloc[0]} of 9** tests "
             "using three seeds at 400, 1,000 and 3,000 draws. The gap is the difference between the two leading scores.")
    with st.expander("Check the nine rankings"):
        st.dataframe(checks[["draws","seed","first","second","gap","Dummy"]].round(3),hide_index=True)
    return checks


def advanced(payload,plan,design,run):
    st.subheader("Would you measure the same thing downstream?")
    st.write("Each formulation pairs the intervention with its own untreated orchard. "
             "Eight water models each use two tillage laws. This optional calculation can take a while.")
    with st.form("e9_routing"):
        package = st.selectbox("Spatial intervention",ss.PLANS[1:],index=ss.PLANS[1:].index(plan) if plan!="Untreated" else 2)
        capacity = st.slider("Transport capacity (±%)",5,75,50,5)
        depth = st.slider("Tillage depth (±%)",5,60,30,5)
        st.form_submit_button("Apply routing assumptions")
    result = lab.downstream(payload,package,run.x,design["seed"],capacity,depth,design["bins"])
    settings = result.settings
    st.caption(f"{package} · {settings['treated_ha']:.3f} ha treated on {settings['common_ha']:.3f} shared ha "
               f"· {settings['passes']} tillage passes per year. TC₀ sets transport capacity. Depth controls tillage.")
    q = st.radio("Outcome",["Remaining","Avoided"],index=1,horizontal=True)
    metric = st.radio("Soil or sediment",spatial.prior.METRICS,index=1,horizontal=True)
    st.caption("Gross measures soil detached by water. Positive net sums losses on eroding cells after "
               "redistribution. Outlet measures exported sediment.")
    scores = result.scores.xs((q,metric),level=("question","metric"))
    frame = scores.PAWN.unstack().loc[spatial.prior.NAMES,spatial.LABELS]
    matrix(frame)
    real = frame[spatial.FACTORS].dropna(how="all")
    if len(real):
        leaders = real.eq(real.max(axis=1),axis=0).sum()
        st.write("First including ties · " + " · ".join(f"{NAMES[k]} **{n}**" for k,n in leaders.items() if n))
    else:
        st.info("No ranking is available for this constant outcome.")
    model = st.selectbox("Inspect one formulation",spatial.prior.NAMES)
    detail(scores.loc[model],"spatial")
    return result


def decide(data,source,plan,design,run,checks,process,payload):
    st.subheader("What would you measure first?")
    choice = st.selectbox("Choose a measurement for annual gross loss",ss.FACTORS,index=None,format_func=NAMES.get)
    if choice:
        scores = run.scores.xs((plan,"Annual"),level=("plan","period"))
        st.write(f"**{plan}** · {NAMES[choice]} scores **{scores.at[choice,'PAWN']:.3f}** "
                 f"against **{scores.at['Dummy','PAWN']:.3f}** for Dummy.")
        if scores.at[choice,"PAWN"] <= scores.at["Dummy","PAWN"]:
            st.warning("This estimate does not clear the noise check. What other evidence supports your choice?")
    st.info("Name the season and outcome you want to improve. Explain whether your choice survives another "
            "sample and whether the measurement is feasible. A high sensitivity score alone cannot tell you the cost of reducing uncertainty.")
    signature = (payload,plan,design,process.settings if process else None)
    if st.button("Save paired draws for Explore 10",type="primary"):
        archive,decision = lab.package(data,design,plan,run,checks,process)
        st.session_state["e9_trial"] = dict(archive=archive,decision=decision,signature=signature,
                                         investments=payload,
                                         label=f"{source} · {design['draws']:,} draws · seed {design['seed']}")
    saved = st.session_state.get("e9_trial")
    if saved:
        st.success(f"Saved in this session · {saved['label']}")
        if signature != saved["signature"]:
            st.warning("The saved experiment differs from this one. Save again to replace it.")
        st.download_button("Download all draws, rankings and checks",saved["archive"],
                           "Montefrio_Seasonal_streamlit.zip","application/zip")
    st.caption("Explore 10 compares all four gross-loss alternatives on these same draws. "
               "The download includes the optional spatial results when enabled.")
    finish("Explore 9","pages/31_E10_Robust_Decisions.py","Next · Explore 10 · Robust decisions under uncertainty")


def main():
    one,two,three,four = lesson_header("Explore 9","Sensitivity across seasons and scenarios",
        "Would you monitor the same process to predict soil loss and to estimate the benefit of a plan?",
        "Montefrío · SAFE Toolbox",["Read","Vary","Test","Decide"],"🍂")
    with one:
        read()
    with two:
        data,payload,source,plan,design,run = vary()
    with three:
        checks = test(data,plan,design,run)
        process = None
        if st.toggle("Explore 16 water and tillage formulations"):
            process = advanced(payload,plan,design,run)
    with four:
        decide(data,source,plan,design,run,checks,process,payload)


main()
