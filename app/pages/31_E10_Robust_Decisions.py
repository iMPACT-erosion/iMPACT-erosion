"""Explore 10 · Choose one investment before the weather is known."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import decision_lab as lab
from decision_lab import rd, multi
from lesson_ui import lesson_header, predict
from ui import render_checkpoint

RULES = {
    "Mean loss": "Minimise average loss across the selected draws.",
    "Worst loss": "Minimise the largest loss observed in any selected draw.",
    "Max regret": "Minimise the largest gap to the best affordable plan in the same draw.",
    "Target met (%)": "Maximise the share of draws meeting your soil-saving target.",
}


@st.fragment
def read():
    st.subheader("Two seasons, one contract")
    st.write("The grower must sign before the rain arrives. Both plans fit the budget. "
             "Consider two equally weighted examples of annual loss.")
    predict("Plan A loses 50 or 140 tonnes. Plan B loses 90 or 110. Which has the lower average?",
            {"Plan A":"", "Plan B":"Add the two losses for each plan before dividing by two."},
            "Plan A", "A averages 95 tonnes and B averages 100. B has the smaller worst loss.", "e10_guess")
    choice = st.radio("Which contract would you sign?", ["Plan A","Plan B"],horizontal=True)
    storm = st.slider("Loss under A in the stormy year (t/yr)", 100, 180, 140, 5)
    values = np.array([[50,storm],[90,110]])
    fig = go.Figure()
    for name,y,col in zip(["Plan A","Plan B"],values,["#27839b","#da802d"]):
        fig.add_bar(name=name,x=["Mild year","Stormy year"],y=y,marker_color=col,
                    text=y,textposition="inside")
    fig.update_layout(height=250,barmode="group",legend_orientation="h",
                      margin=dict(t=6,b=5),yaxis_title="Soil lost (t/yr)")
    st.plotly_chart(fig)
    v = values[int(choice=="Plan B")]
    st.write(f"**{choice}** · mean **{v.mean():.1f}** · worst loss **{v.max()}** · "
             f"maximum regret **{(v-values.min(axis=0)).max()} t/yr**.")
    st.info("Regret is the extra soil lost compared with the best affordable choice for that year. "
            "Move the slider until you would switch contracts. Which risk matters to you?")
    st.caption("This example stays separate from the Montefrío analysis.")


def choose():
    st.subheader("What can the grower afford?")
    nine = st.session_state.get("e9_trial")
    eight = st.session_state.get("e8_budget")
    sources = {}
    if nine:
        sources["Explore 9 · saved paired draws"] = (nine.get("investments",nine["signature"][0]),nine["archive"])
    if eight:
        sources["Explore 8 · saved investments with fresh default draws"] = (eight["archive"],None)
    sources["Supplied Montefrío example"] = (None,None)
    source = st.selectbox("Evidence for this decision",list(sources))
    payloads = sources[source]
    data = lab.inputs(*payloads)
    st.write(f"**{len(data.losses):,} paired futures** · each plan faces the same weather, soil and "
             f"delivery conditions. Cover costs **€{data.cover:g}** and strips **€{data.strip:g}** per hectare per year.")
    if payloads[1]:
        st.caption(nine["label"] + " · The original investment areas and costs travel with these draws.")
    else:
        st.caption("Explore 9 defaults · seasonal erosivity ±25%, soil erodibility ±15%, "
                   "40–100% of planned effectiveness delivered. These are illustrative ranges.")
    a,b = st.columns(2)
    budget = a.slider("Annual ceiling (€)",0,max(3000,int(data.budget*2)),int(data.budget),50,
                      key=f"e10_budget_{data.budget}")
    target = b.slider("Minimum saving (%)",0,60,20,5)
    premium = st.slider("Change in strip price (%)",-50,100,0,5)
    severe = st.toggle("Keep only the highest untreated losses")
    st.caption("The filter keeps draws at or above the 75th percentile of untreated gross loss. "
               "The ceiling filters fixed investments. It never resizes the treated area.")
    rule = st.selectbox("Decision rule",rd.RULES,index=2)
    st.info(RULES[rule])
    settings = dict(budget=budget,target=target,premium=premium,severe=severe,rule=rule)
    run = lab.assess(data,**settings)
    offers = pd.DataFrame({"Area (ha)":data.plans.ha, "Annual cost (€)":run.cost,
                           "Affordable":run.cost<=budget+1e-8})
    st.dataframe(offers.round(3))
    if (data.plans.ha==0).all():
        st.warning("All treatment areas are zero. Return to Explore 8 to fund an intervention.")
    elif len(run.report)==1:
        st.warning("Only the untreated orchard fits this ceiling. Increase the budget or redesign the areas in Explore 8.")
    chosen = st.radio("Pick a plan before opening Test", list(run.report.index),horizontal=True,
                      index=min(1,len(run.report)-1))
    st.write(f"**{chosen}** commits **€{run.cost[chosen]:,.2f}/yr** for "
             f"**{data.plans.ha[chosen]:.3f} ha**. Test it against **{len(run.losses):,}** draws.")
    with st.expander("Play one draw"):
        pos = st.number_input("Draw position in this selection",1,len(run.losses),1)
        draw = run.losses.index[pos-1]
        if st.button("Reveal this draw"):
            st.write(f"Draw {draw} · {chosen} loses **{run.losses.at[draw,chosen]:,.1f} t/yr**. "
                     f"Regret is **{run.regret.at[draw,chosen]:,.1f} t/yr**.")
            st.dataframe(pd.DataFrame({"Loss (t/yr)":run.losses.loc[draw],
                                       "Regret (t/yr)":run.regret.loc[draw]}).round(2))
    return data, payloads, settings, run, chosen, source


def compare(data, settings, run, chosen):
    rule = settings["rule"]
    st.subheader("Would you keep your first choice?")
    st.write(f"**{rule}** favours **{' / '.join(run.leaders)}**. Your initial choice is **{chosen}**.")
    values = run.report[rule]
    units = "%" if rule=="Target met (%)" else "t/yr"
    fig = go.Figure(go.Bar(x=values.index,y=values,marker_color=[
        "#108576" if name in run.leaders else "#6487a2" for name in values.index],
        text=[f"{v:,.1f}" for v in values],textposition="outside",cliponaxis=False))
    fig.update_layout(height=265,yaxis_title=f"{rule} ({units})",yaxis_range=[0,max(1,values.max()*1.25)],
                      margin=dict(t=15,b=8))
    st.plotly_chart(fig)
    st.caption("Teal marks all tied leaders. The target compares each plan with untreated loss in the same draw. "
               "Shortfall is the loss above that target. All loss measures are tonnes per year.")
    st.dataframe(run.report.round(2))
    with st.expander("Compare the four rules and original estimates"):
        for criterion in rd.RULES:
            st.write(f"**{criterion}** · {' / '.join(rd.leaders(run.report,criterion))}")
        st.dataframe(pd.DataFrame({"Original t/yr":data.plans.nominal_t_yr.loc[run.report.index],
                                   "Mean t/yr":run.losses.mean()}).round(2))
    st.subheader("Which future challenges your choice?")
    cases = {"Worst loss":run.losses[chosen].idxmax(),"Largest regret":run.regret[chosen].idxmax(),
             "Largest shortfall":(run.losses[chosen]-run.limit).clip(lower=0).idxmax()}
    case = st.radio("Inspect a difficult draw", list(cases),horizontal=True)
    i = cases[case]
    row = run.losses.loc[i]
    best = row.idxmin()
    st.write(f"**Draw {i}** · {chosen} loses **{row[chosen]:,.1f} t/yr**. "
             f"An affordable best choice is **{best}** at **{row.min():,.1f} t/yr**. "
             f"Regret is **{run.regret.at[i,chosen]:,.1f} t/yr** and the shortfall is "
             f"**{max(0,row[chosen]-run.limit[i]):,.1f} t/yr**.")
    with st.expander("Inspect rainfall, soil and implementation in this draw"):
        st.caption("R and K are multipliers. Cover and Strips are fractions of the planned effectiveness.")
        st.dataframe(data.inputs.loc[i].rename("Input").round(3))
        st.dataframe(row.rename("Annual loss (t/yr)").round(2))
    checks = lab.stress(data,settings,chosen)
    st.subheader("Could a new price reverse your decision?")
    st.write(f"**{chosen}** stays affordable in **{checks.chosen_feasible.sum()} of 6** tests "
             f"and leads, including ties, in **{checks.chosen_leads.sum()}**. These six tests vary strip prices "
             "around the original quote and repeat the comparison for high-loss draws.")
    show = checks[["high_loss_only","strip_change_pct","leaders","chosen_cost","chosen_feasible"]].copy()
    show.columns = ["High loss only","Price Δ (%)","Leaders","Your cost (€)","Affordable"]
    st.dataframe(show.round(2),hide_index=True)
    return checks


def spatial_test(payloads, settings, run, chosen):
    st.subheader("One contract across 16 formulations")
    metric = st.radio("What should the contract protect?",multi.METRICS,index=1,horizontal=True)
    st.caption("Gross measures erosion by water. Positive net sums losses on eroding cells after water "
               "redistribution and tillage. Outlet measures sediment leaving the catchment.")
    ensemble = lab.ensemble(*payloads)
    result = multi.assess(ensemble,metric,run.cost,settings["budget"],settings["target"],
                          run.losses.index,settings["rule"])
    st.write(f"**{' / '.join(result.leaders)}** leads on the least favourable model score "
             f"for **{settings['rule']}**. Each model sees the same **{len(run.losses):,} draws**.")
    st.caption("For target attainment we take the lowest success rate across models. For loss and regret we take "
               "the largest value. First counts model-specific wins including ties. Agreement is not a probability.")
    st.dataframe(result.report.round(2))
    plan = st.selectbox("Inspect a contract",list(result.report.index),index=list(result.report.index).index(chosen))
    case = result.cases.loc[plan]
    assert np.isclose(case.regret,result.report.at[plan,"Max regret"])
    st.write(f"**{case.model} · draw {case.draw}** gives the largest regret for **{plan}**. "
             f"Choosing **{case.best}** in that same future would save **{case.regret:,.2f} t/yr** more.")
    info = ensemble.info
    st.caption(f"{info['common_ha']:.3f} shared ha · {info['passes']} tillage passes per year. "
               + ("Replayed saved Explore 9 process inputs and checked the selected plan."
                  if info["checked_plan"]!="No saved process outputs" else
                  "Additional uncertainty uses the Explore 9 defaults for transport capacity (±50%) and tillage depth (±30%)."))
    with st.expander("Inspect model scores and the challenging draw"):
        st.dataframe(result.by_model.round(3))
        st.dataframe(ensemble.inputs.loc[case.draw].rename("Inputs").round(3))
    return result


def decide(data, payloads, settings, run, chosen, checks, process, source):
    st.subheader("What would better information change?")
    bound,monitor = lab.information(data,run.losses)
    st.write(f"Perfect foresight could save at most **{bound:,.2f} t/yr** compared with the best fixed "
             "plan for mean gross loss. This calculation always uses mean loss, even if you selected another rule.")
    with st.expander("Which measurement might change the plan?"):
        st.write("Imagine learning whether each input is above its median before signing. "
                 "Choose the best average plan in each group. The estimated gain uses these same draws, "
                 "so it may be optimistic. A highly sensitive input can leave the best plan unchanged.")
        st.dataframe(monitor.rename(columns={"input":"Input","lower":"At or below median","upper":"Above median",
                                             "potential_t_yr":"Potential t/yr"}).round(3),hide_index=True)
    st.subheader("Write a recommendation for the grower")
    final = st.selectbox("Final recommendation",list(run.report.index),index=list(run.report.index).index(chosen))
    row = run.report.loc[final]
    st.write(f"**{final}** · **€{run.cost[final]:,.2f}/yr** · **{data.plans.ha[final]:.3f} ha**. "
             f"It saves at least **{settings['target']}%** of gross loss in **{row['Target met (%)']:.1f}%** "
             f"of selected draws. Maximum regret is **{row['Max regret']:,.1f} t/yr**.")
    if final not in run.leaders:
        st.info("Your recommendation differs from the gross-loss rule. Explain which risk or practical constraint justifies it.")
    if process:
        st.write(f"Across 16 formulations for **{process.metric}**, the robust choice is **{' / '.join(process.leaders)}**.")
    advice = st.text_area("Which plan would you fund, what could go wrong and what would you monitor?",
                          placeholder="I would fund … because … I would reconsider if …")
    signature = (payloads,settings,chosen,final,advice,process.metric if process else None)
    if st.button("Save my decision and evidence",type="primary"):
        final_checks = checks if final==chosen else lab.stress(data,settings,final)
        archive = lab.package(data,dict(settings,initial_choice=chosen),run,final,final_checks,monitor,advice,process)
        st.session_state["e10_record"] = dict(archive=archive,signature=signature,label=f"{final} · {source}")
    saved = st.session_state.get("e10_record")
    if saved:
        st.success(f"Saved in this session · {saved['label']}")
        if signature!=saved["signature"]:
            st.warning("Your current decision differs from the download. Save again to update it.")
        st.download_button("Download decision, advice and supporting tables",saved["archive"],
                           "Montefrio_Decision_streamlit.zip","application/zip")
    st.divider()
    render_checkpoint("Explore 10")
    st.page_link("pages/29_E8_Mitigation.py",label="Redesign the investments in Explore 8")
    st.page_link("pages/30_E9_Seasonal_Sensitivity.py",label="Review uncertainty in Explore 9")
    st.page_link("Home.py",label="Back to all lessons")


def main():
    one,two,three,four = lesson_header("Explore 10","Robust decisions under uncertainty",
        "Which plan would you sign before you know what the next year will bring?",
        "Montefrío · final decision",["Read","Choose","Test","Decide"],"🧭")
    with one:
        read()
    with two:
        data,payloads,settings,run,chosen,source = choose()
    with three:
        checks = compare(data,settings,run,chosen)
        process = None
        if st.toggle("Compare one contract across 16 formulations"):
            process = spatial_test(payloads,settings,run,chosen)
    with four:
        decide(data,payloads,settings,run,chosen,checks,process,source)


main()
