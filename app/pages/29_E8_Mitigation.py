"""Explore 8 · Compare three investments on the same orchard."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import mitigation_budget as lab
from mitigation_budget import mit, multi
from lesson_ui import finish, lesson_header, predict


@st.fragment
def read():
    st.subheader("Protect more land or protect each hectare more?")
    st.write("Imagine a grower with €1,200 a year. Four months of ground cover cost €200 per hectare. "
             "Contour strips cost €400. Applying both to the same hectare costs €600.")
    predict("Which option reaches the most land?",
            {"Cover": "", "Strips": "Divide the budget by the cost per hectare.",
             "Both": "Both measures must be paid for on each hectare."},
            "Cover", "€1,200 buys six hectares of cover, three of strips or two with both.", "e8_guess")
    budget = st.slider("Try a different example budget (€/yr)", 0, 3600, 1200, 100)
    hectares = budget/np.array([200,400,600])
    fig = go.Figure(go.Bar(x=mit.NAMES, y=hectares, marker_color=mit.COLORS,
                           text=[f"{h:.2f} ha" for h in hectares], textposition="outside"))
    fig.update_layout(height=240, yaxis_title="Hectares", yaxis_range=[0,max(1,1.3*hectares.max())],
                      margin=dict(t=8,b=5))
    st.plotly_chart(fig)
    st.write(f"**Cover** {hectares[0]:.2f} ha · **Strips** {hectares[1]:.2f} ha · **Both** {hectares[2]:.2f} ha.")
    st.info("Which saves the most soil? Think about where each hectare lies and when storms arrive. "
            "In Spend, try to bring gross soil loss back to the historical level.")
    st.caption("This example is independent of the orchard budget. All prices are teaching assumptions.")


def spend():
    st.subheader("Spend the same budget three ways")
    saved = st.session_state.get("e7_trial")
    if saved and "combined" not in saved:
        st.info("Save the comparison again in Explore 7 to include the previous plan map.")
        saved = None
    if saved and not st.toggle("Use saved Explore 7 comparison", value=True):
        saved = None
    base, m = lab.inputs(saved)
    st.caption(f"{base.source} · {base.valid.sum()*base.ha:.3f} ha. Each alternative starts with "
               "the trial climate and original management. The previous plan is a benchmark with unknown cost.")
    left, right = st.columns(2)
    budget = left.slider("Annual budget (€)", 0, 8000, 1200, 100)
    place = right.selectbox("Treat first", ["Highest loss", "Local patch"])
    st.caption("Highest loss starts with the most eroding cells. Local patch starts near the centre of the orchard.")
    left, right = st.columns(2)
    cover_cost = left.slider("Cover (€/ha/yr)", 50, 800, 200, 25)
    strip_cost = right.slider("Contour strips (€/ha/yr)", 50, 1200, 400, 25)
    with st.expander("Change the season and local effectiveness"):
        start = mit.MONTHS.index(st.selectbox("First of four consecutive months", mit.MONTHS, index=2))+1
        ground = st.slider("Extra ground cover (%)", 0, 100, 75, 5)
        target_p = st.slider("Contour strip factor P", .05, 1., .35, .05)
        st.write(f"Extra cover reduces exposure by {ground*.9:.1f}% in the active months. "
                 f"Strips lower the support factor from {base.P:.2f} to {min(target_p,base.P):.2f}. "
                 "The second measure acts on the soil loss remaining after the first.")
    plan = dict(budget=budget, place=place, cover_cost=cover_cost, strip_cost=strip_cost,
                start=start, ground=ground, target_p=target_p)
    run = lab.compare(base,m,**plan)
    table = run.table
    st.write(f"**Historical loss** {run.historical:,.1f} t/yr · **Trial climate alone** {run.total:,.1f} t/yr "
             f"· **Previous plan** {run.previous:,.1f} t/yr.")
    st.write(f"To reach the historical level, avoid **{run.needed:,.1f} t/yr**. "
             f"Cover starts in **{mit.MONTHS[start-1]}** and lasts four months.")
    fig = go.Figure()
    for name,color in zip(mit.NAMES,mit.COLORS):
        cost, avoided = run.curves[name]
        # Keep whole-cell steps while bounding the number of points sent to the browser.
        end = min(len(cost)-1, np.searchsorted(cost,max(budget*1.25,2000)))
        idx = np.unique(np.r_[np.linspace(0,end,min(450,end+1),dtype=int),int(table.at[name,"cells"])])
        fig.add_scatter(x=cost[idx], y=avoided[idx], mode="lines", name=name, line_color=color,
                        hovertemplate="€%{x:.2f} · %{y:.1f} t/yr<extra>"+name+"</extra>")
        fig.add_scatter(x=[table.at[name,"spent"]],y=[table.at[name,"avoided"]],mode="markers",
                        marker=dict(color=color,size=11),showlegend=False,name=name)
    fig.add_hline(y=run.needed,line_dash="dot",annotation_text="Target")
    fig.add_vline(x=budget,line_dash="dash")
    fig.update_layout(height=340,legend_orientation="h",xaxis_title="Annual spending (€)",
                      yaxis_title="Avoided loss (t/yr)",margin=dict(t=25,b=5))
    st.plotly_chart(fig)
    st.write(f"**Most soil saved · {lab.winner(table.avoided)}** · {table.avoided.max():,.1f} t/yr. "
             "Dots show actual spending at your budget. Only whole cells can be treated.")
    st.dataframe(table[["treated_ha","spent","unspent","avoided","euros_per_t","remaining"]].rename(
        columns=dict(treated_ha="ha",spent="Spent €",unspent="Left €",avoided="Saved t/yr",
                     euros_per_t="€/t saved",remaining="Left t/yr")).round(3))
    st.caption("Cost per tonne is undefined when no soil is saved. The budget can exceed the cost of treating the whole orchard.")
    return base, m, plan, run, saved["passes"] if saved else 2


def test(base, m, plan, run):
    st.subheader("How much would recovery cost?")
    for name, row in run.table.iterrows():
        if np.isnan(row.recovery_eur_yr):
            text = "Even treating the whole orchard falls short."
        elif run.needed < 1e-8:
            text = "The untreated trial climate already meets the target."
        else:
            text = f"€{row.recovery_eur_yr:,.2f}/yr minimum · " + ("within budget" if row.within_budget else "over budget")
        st.write(f"**{name}** · {text}")
    focus = st.radio("Map avoided soil loss", mit.NAMES, index=1, horizontal=True)
    layers = {k: base.A-v for k,v in run.rates.items()}
    positive = np.concatenate([a[a>0] for a in layers.values()])
    limit = np.percentile(positive,98) if positive.size else 1.
    fig = go.Figure(go.Heatmap(z=layers[focus],zmin=0,zmax=limit,colorscale="YlGn",hoverongaps=False,
                    customdata=run.masks[focus].astype(int),
                    hovertemplate="Selected %{customdata} (1 = yes)<br>Saved %{z:.2f} t/ha/yr<extra></extra>"))
    fig.update_layout(height=300,margin=dict(t=5,b=5,l=5,r=5),xaxis_visible=False,
                      yaxis=dict(visible=False,autorange="reversed",scaleanchor="x"))
    st.plotly_chart(fig)
    row = run.table.loc[focus]
    st.write(f"**{focus}** treats **{row.treated_ha:.3f} ha** at a local reduction of "
             f"**{1-row.ratio:.1%}**. The resulting loss is **{row.gap_t_yr:+,.1f} t/yr** relative to the historical target.")
    st.caption(f"All maps share a colour limit of {limit:.1f} t/ha/yr. Hover for exact rates.")
    st.subheader("What if the price estimate is wrong?")
    tests = lab.challenge(base,m,plan)
    st.write("Keep the budget fixed. Compare two locations and strip prices 25% below and above your estimate.")
    st.dataframe(tests.round(2),hide_index=True)
    count = (tests["Most tonnes avoided"]==lab.winner(run.table.avoided)).sum()
    st.write(f"The same top choice, including ties, appears in **{count} of 6** comparisons.")
    return tests


def downstream(base, run, default_passes):
    st.subheader("Does the same investment protect the outlet?")
    passes = st.slider("Tillage passes per year across all alternatives",0,5,default_passes)
    result = lab.ensemble(base,run.calendar,run.table,run.masks,passes)
    frame, settings, equations = result
    objective = st.radio("Which loss do you want to reduce?",multi.METRICS,index=1,horizontal=True)
    st.caption({"Gross":"Water erosion before deposition.", "Positive net":"Loss summed over cells eroding after water redistribution and tillage.",
                "Outlet":"Sediment exported after deposition and channel storage."}[objective])
    target = st.number_input("Minimum saving (t/yr)", min_value=0.,value=60.,step=10.)
    values = multi.benefits(frame,objective)
    high = values.max(axis=1).to_numpy()[:,None]
    leaders = np.isclose(values, high, rtol=1e-9, atol=1e-8) & (high>1e-8)
    scores = pd.DataFrame({"Min t/yr":values.min(),"Max t/yr":values.max(),
                           "First incl. ties":leaders.sum(axis=0),"Meet target / 16":(values>=target-1e-8).sum()})
    st.dataframe(scores.round(2))
    st.write(f"**{settings['common_ha']:.3f} shared ha** · {(high<=1e-8).sum()} of 16 formulations "
             "find no positive saving. Keep the land fixed and switch objectives to see whether the ranking changes.")
    st.caption("Eight water formulations are each paired with two tillage laws. They share inputs, "
               "so counts describe agreement. They do not estimate probabilities. The outlet calculation "
               "uses 25% channel retention and excludes tillage export.")
    with st.expander("Inspect the 16 formulations and water balances"):
        st.dataframe(values.round(3))
        st.dataframe(equations)
        st.dataframe(frame.round(3),hide_index=True)
    return result


def decide(base, plan, run, tests, process):
    st.subheader("Which investment would you recommend?")
    choice = st.radio("Your recommendation",["Cover","Strips","Both","No action"],index=None,horizontal=True)
    if choice:
        saved,spent = (0.,0.) if choice=="No action" else run.table.loc[choice,["avoided","spent"]]
        gap = run.total-saved-run.historical
        st.write(f"**{choice}** spends **€{spent:,.2f}/yr** and avoids **{saved:,.1f} t/yr** of gross loss. "
                 f"The remaining loss is **{gap:+,.1f} t/yr** relative to the historical level.")
        if gap>1e-8:
            st.warning("The historical target is still out of reach with this choice and budget.")
        else:
            st.success("The historical target is met. Could you spend less?")
    st.info("Explain your recommendation to the grower. Which matters most here — the tonnes saved, "
            "the cost of reaching the target or the sediment leaving the orchard? Which price would you verify first?")
    label = f"€{plan['budget']:,}/yr · {plan['place']} · cover from {mit.MONTHS[plan['start']-1]}"
    signature = (base.source, plan, tuple(run.calendar.R_trial), tuple(run.calendar.C), base.A.tobytes(),
                 base.P, process[1]["passes"] if process else None)
    if st.button("Save all alternatives for Explore 9",type="primary"):
        payload,data = lab.package(base,plan,run,tests,process)
        inputs = {k:getattr(data,k) for k in ("total","months","strip_ratio","summary")}
        st.session_state["e8_budget"] = dict(label=label,signature=signature,archive=payload,inputs=inputs)
    frozen = st.session_state.get("e8_budget")
    if frozen:
        st.success(f"Saved in this session · {frozen['label']}")
        if signature != frozen["signature"]:
            st.warning("Your saved investments differ from this trial. Save again to replace them.")
        st.download_button("Download all maps, costs and comparisons",frozen["archive"],
                           "Montefrio_Mitigation_streamlit.zip","application/zip")
    finish("Explore 8","pages/30_E9_Seasonal_Sensitivity.py","Next · Explore 9 · Sensitivity across seasons and scenarios")


def main():
    one,two,three,four = lesson_header("Explore 8","Comparing mitigation strategies",
        "With a fixed budget, should you protect more land or combine measures on fewer hectares?",
        "Montefrío · annual budget",["Read","Spend","Test","Decide"],"💶")
    with one:
        read()
    with two:
        base,m,plan,run,passes = spend()
    with three:
        tests = test(base,m,plan,run)
        process = None
        if st.toggle("Compare three objectives across 16 formulations"):
            process = downstream(base,run,passes)
    with four:
        decide(base,plan,run,tests,process)


main()
