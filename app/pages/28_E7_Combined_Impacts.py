"""Explore 7 · What changes when the same land plan meets a different climate?"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import crossed_scenarios as lab
from lesson_ui import finish, lesson_header, predict
from storm_experiment import bars


@st.fragment
def read():
    st.subheader("One field, four possible outcomes")
    st.write("A field loses 100 tonnes each year. More erosive rain raises that to 140. "
             "Ground cover prevents a quarter of the loss under either climate.")
    predict("When does the same cover save more tonnes?",
            {"Under more erosive rain": "", "The same amount in both": "Compare a quarter of 100 with a quarter of 140.",
             "Under historical rain": "Which starting loss is larger?"},
            "Under more erosive rain", "A quarter of 140 saves 35 tonnes. A quarter of 100 saves 25.", "e7_guess")
    cut = st.slider("Local reduction with cover (%)", 0, 60, 25, 5)
    st.plotly_chart(bars(["Historical rain", "Trial rain"], [100, 140],
                         [100-cut, 140*(1-cut/100)], "t/yr", "Climate", ("Without cover", "With cover")))
    st.write(f"Adding the separate changes gives **{140-cut:.1f} t/yr**. Applying the cover to "
             f"the new climate gives **{140*(1-cut/100):.1f} t/yr**. "
             f"The difference is the **interaction** ({-.4*cut:+.1f} t/yr).")
    st.caption("In Mix, use the same selected cells for every comparison. The field above is an illustration.")


def mix():
    st.subheader("Can the plan offset the climate change?")
    saved = st.session_state.get("e6_plan")
    options = ["Montefrío example", "Manual experiment"]
    if saved:
        options.insert(0, "Saved Explore 6 plan")
    source = st.selectbox("Starting point", options)
    if source == "Saved Explore 6 plan":
        base, mask, months, label = (saved[k] for k in ("base", "mask", "months", "label"))
    else:
        base, mask, months, label = lab.supplied()
    if source == "Manual experiment":
        factor = st.slider("Annual erosivity multiplier", .7, 1.8, 1.25, .05)
        protection = st.slider("Year-round reduction on priority land (%)", 0, 80, 50, 5)
        months = months.assign(R1=months.R0*factor, C_new=months.C*(1-protection/100))
        label = f"Highest-loss 20% · {protection}% local reduction · R × {factor:.2f}"
    st.write(f"**{label}** · {mask.sum()*base.ha:.3f} of {base.valid.sum()*base.ha:.3f} ha.")
    st.caption("At 0% keep the original conditions. At 100% apply the full change. "
               "Land changes the strength of the intervention on the same cells. Neither slider is a probability.")
    a, b = st.columns(2)
    climate = a.slider("Climate change applied (%)", 0, 100, 100, 5)
    land = b.slider("Land change applied (%)", 0, 100, 100, 5)
    shift = st.slider("Shift the trial rain by months · positive means later", -6, 6, 0)
    threshold = st.slider("Flag losses above this rate (t/ha/yr)", 1, 200, 100,
                          help="Only affects the area classification in Test.")
    plan = dict(climate=climate, land=land, shift=shift, threshold=threshold)
    trial = lab.run(base, mask, months, **plan)
    B, F, L, J = trial.report["t/yr"]
    st.plotly_chart(bars(["Historical climate", "Trial climate"], [B, F], [L, J],
                         "t/yr", "Gross soil loss", ("Original land", "With plan")))
    st.write(f"**Historical climate** {B:,.1f} → {L:,.1f} t/yr · **Trial climate** "
             f"{F:,.1f} → {J:,.1f} t/yr. Positive savings mean less gross erosion.")
    for col, title, value in zip(st.columns(3), ["Saved historically", "Saved in trial", "Interaction"],
                                 [B-L, F-J, trial.interaction]):
        col.metric(title, f"{value:+,.1f} t/yr")
    st.info(f"Adding the two separate changes predicts **{F+L-B:,.1f} t/yr**. "
            f"The combined estimate is **{J:,.1f} t/yr** ({J/B-1:+.1%} from baseline). "
            "Set either slider to zero. What happens to the interaction?")
    return base, mask, label, plan, trial


def show_map(z, colors, low, high, unit, discrete=False):
    fig = go.Figure(go.Heatmap(z=z, colorscale=colors, zmin=low, zmax=high,
                    hoverongaps=False, showscale=not discrete,
                    hovertemplate="Row %{y}, column %{x}<br>%{z:.2f} "+unit+"<extra></extra>"))
    fig.update_layout(height=315, margin=dict(t=5,b=5,l=5,r=5), xaxis_visible=False,
                      yaxis=dict(visible=False, autorange="reversed", scaleanchor="x"))
    st.plotly_chart(fig)


def test(base, plan, t):
    st.subheader("How far can the climate change before the plan falls short?")
    B = t.report.at["Baseline", "t/yr"]
    first, last = t.first, t.last
    st.write(f"At 0% climate change the plan gives **{first:,.1f} t/yr**. At 100% it gives "
             f"**{last:,.1f} t/yr**. The target is at most **{B:,.1f} t/yr**.")
    if max(first,last) <= B+1e-8:
        st.success("All climate settings meet the target at this land setting and seasonal shift.")
    elif min(first,last) > B+1e-8:
        st.warning("No climate setting meets the target. Try a different land plan.")
    else:
        limit = np.clip(100*(B-first)/(last-first), 0, 100)
        direction = "at or below" if last > first else "at or above"
        st.info(f"Keep the climate slider **{direction} {limit:.2f}%** to stay within the historical loss. "
                "Try the nearest settings on either side in Mix.")
    delta = t.months.interaction_t_yr
    fig = go.Figure(go.Bar(x=delta.index, y=delta, marker_color=np.where(delta<0, "#19877f", "#df8034")))
    fig.update_layout(height=240, margin=dict(t=5,b=5), yaxis_title="Interaction (t/yr)")
    st.plotly_chart(fig)
    if delta.abs().max() > 1e-8:
        month = delta.abs().idxmax()
        st.write(f"**{month}** contributes the largest interaction ({delta[month]:+.1f} t/yr). "
                 "Negative values mean the plan saves more tonnes under the trial climate in that month.")
    else:
        st.write("There is no monthly interaction. Check whether rainfall and exposure change together on selected land.")
    layer = st.radio("Inspect the orchard", ["Threshold", "Baseline", "Combined", "Interaction"], horizontal=True)
    if layer == "Threshold":
        show_map(t.codes, ["#d0d9de", "#128276", "#e98930", "#83334d"], 0, 3, "class", True)
        st.caption("0 grey · neither above. 1 green · baseline only. 2 orange · newly above. 3 burgundy · both above.")
    elif layer == "Interaction":
        span = max(1e-6, np.nanmax(abs(t.maps[layer])))
        show_map(t.maps[layer], ["#128276","#eeeeee","#e98930"], -span, span, "t/ha/yr")
        st.caption("Green indicates a negative interaction. Outside the selected cells the interaction is zero.")
    else:
        high = np.nanpercentile([base.A,t.maps["Combined"]], 98)
        show_map(t.maps[layer], "YlOrRd", 0, high, "t/ha/yr")
        st.caption(f"Both rate maps share a colour limit of {high:.1f} t/ha/yr.")
    st.write(f"Above **{plan['threshold']} t/ha/yr** · {t.report.at['Baseline','Above (ha)']:.3f} → "
             f"**{t.report.at['Combined','Above (ha)']:.3f} ha**. Newly above · **{t.areas.loc['New'].sum():.3f} ha**.")
    with st.expander("Check the four cases, the areas and the monthly balance"):
        st.dataframe(t.report.round(3))
        st.dataframe(t.areas.round(4))
        st.dataframe(t.months.round(4))


def follow(base, mask, plan, t):
    st.subheader("Where does the soil go?")
    st.write("Water can carry soil to the outlet or deposit it downslope. Tillage moves soil "
             "between cells. Fewer passes can reduce erosion on a crest and deposition at its foot.")
    a, b = st.columns(2)
    before = a.slider("Original passes per year", 0, 5, 2)
    after = b.slider("Proposed passes per year", 0, 5, 1)
    effective = before + plan["land"]/100*(after-before)
    st.caption(f"Selected land receives {effective:.2f} passes per year on average at the current land setting. "
               "The model combines eight rainfall, soil and slope formulations with two tillage laws.")
    data = lab.prepare(base, mask, t.months, plan)
    result, benefits = lab.evaluate(data, before, after)
    values = benefits.positive_net_t_yr
    st.write(f"On **{data.settings['common_ha']:.3f} shared ha** ({data.settings['treated_ha']:.3f} treated), "
             f"**{(values>1e-8).sum()} of 16** formulations reduce total loss from net-eroding cells. "
             f"Savings range from **{values.min():+,.1f} to {values.max():+,.1f} t/yr**.")
    show_map(lab.processes.layer(data,lab.processes.votes(result)), "Viridis", 0, 16, "of 16")
    st.caption("Each cell counts formulations with lower signed net loss under the plan than under climate "
               "alone. A negative signed loss means deposition. Agreement is not a probability.")
    model = st.selectbox("Inspect a formulation", lab.processes.NAMES)
    row = benefits.loc[model]
    st.write(f"**{model}** · avoided export at the outlet **{row.outlet_t_yr:+.1f} t/yr** · "
             f"change in area above the net loss threshold (climate minus combined) **{row.hotspot_ha:+.3f} ha**.")
    with st.expander("Inspect sediment budgets and all 16 estimates"):
        st.caption("Tillage conserves mass on shared land. Water erosion is balanced by deposition, "
                   "channel storage and sediment export. Routing assumes 25% channel retention and a fixed transport coefficient of 20.")
        st.dataframe(result.summary.loc[model].round(3))
        st.dataframe(benefits.round(3))
        st.dataframe(data.ledger.round(3))
    return data, result


def decide(base, mask, label, plan, t, extra):
    B,F,L,J = t.report["t/yr"]
    st.subheader("Would you recommend the plan?")
    st.write(f"**{label}** · climate {plan['climate']}% · land {plan['land']}% · shift {plan['shift']:+d} months.")
    st.write(f"Under trial rain the plan saves **{F-J:+,.1f} t/yr**. The orchard still ends up "
             f"**{J-B:+,.1f} t/yr** relative to the historical baseline.")
    st.info("Would you keep the calendar, change the location or ask for more evidence? "
            "Use the historical target and one map to explain your choice. Gross loss and sediment export answer different questions.")
    signature = (label, str(base.source), plan, tuple(t.report["t/yr"]), tuple(t.months.R_trial),
                 tuple(t.months.C_trial), mask.tobytes(), (extra[1].before, extra[1].after) if extra else None)
    if st.button("Save comparison for Explore 8", type="primary"):
        st.session_state["e7_trial"] = dict(base=base, climate=t.maps["Climate"], months=t.months,
            combined=t.maps["Combined"], passes=extra[1].before if extra else 2,
            label=label, signature=signature, archive=lab.archive(base, mask, plan, t, label, extra))
    saved = st.session_state.get("e7_trial")
    if saved:
        st.success(f"Saved in this session · {saved['label']}")
        if signature != saved["signature"]:
            st.warning("The saved trial differs from this comparison. Save again to replace it.")
        st.download_button("Download maps, calendars and results", saved["archive"],
                           "Montefrio_Combined_streamlit.zip", "application/zip")
    st.caption("Explore 8 starts from the climate-only map and reallocates the trial land calendar under a budget.")
    finish("Explore 7", "pages/29_E8_Mitigation.py", "Next · Explore 8 · Comparing mitigation strategies")


def main():
    one, two, three, four = lesson_header("Explore 7", "Combined climate and land use impacts",
        "Can a plan save soil and still leave the orchard worse off than before?",
        "Montefrío · climate and management", ["Read", "Mix", "Test", "Decide"], "🌦️")
    with one:
        read()
    with two:
        base, mask, label, plan, trial = mix()
    with three:
        test(base, plan, trial)
        extra = None
        if st.toggle("Explore water and tillage across 16 formulations"):
            extra = follow(base, mask, plan, trial)
    with four:
        decide(base, mask, label, plan, trial, extra)


main()
