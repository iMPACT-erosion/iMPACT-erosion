"""Explore 6 · Choose a location and a cover calendar."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import orchard_transition as lab
from orchard_transition import lt
from lesson_ui import finish, lesson_header, predict
from storm_experiment import bars


@st.fragment
def read():
    st.subheader("One hectare to protect")
    st.write("Two equal plots lose 10 and 60 tonnes a year. You can halve soil loss on one of them.")
    predict("Which choice saves more soil across the farm?",
            {"The higher-loss plot": "", "Either plot": "Half of 60 is more than half of 10.",
             "The lower-loss plot": "Think about tonnes saved rather than the final rate."},
            "The higher-loss plot", "The same local cut saves six times as much soil there.", "e6_guess")
    selected = st.radio("Protect one plot", ["Low loss", "High loss"], horizontal=True)
    before = np.array([10., 60.])
    after = before.copy()
    after[int(selected == "High loss")] *= .5
    st.plotly_chart(bars(["Low loss", "High loss"], before, after, "t/yr", "Plot", ("Before", "After")))
    saved = 70 - after.sum()
    st.write(f"You saved **{saved:.0f} t/yr**, or **{saved/70:.1%}** across the farm.")
    st.info("Orchard reduction = share of baseline loss in the selected area × local reduction.")
    st.caption("In Plan, try to save 20% across Montefrío with extra cover on at most 20% of the land for up to four months.")


def patch(base):
    st.write("Tap a coloured cell to centre the patch, or move the two sliders. "
             "The nearest eligible cells fill the area budget.")
    y, x = np.where(base.valid)
    ss = st.session_state
    ss.setdefault("e6_x", 50)
    ss.setdefault("e6_y", 50)

    def locate():
        points = ss["e6_pick"].selection.points
        if points:
            for name, axis, field in [("e6_x", x, "x"), ("e6_y", y, "y")]:
                ss[name] = int(round(100*(points[0][field]-axis.min())/np.ptp(axis)))

    fig = go.Figure(go.Scattergl(x=x, y=y, mode="markers", marker=dict(
        color=base.A[base.valid], colorscale="YlOrRd", cmin=0,
        cmax=np.nanpercentile(base.A, 98), size=5, symbol="square"),
        hovertemplate="Baseline %{marker.color:.1f} t/ha/yr<extra></extra>"))
    fig.update_layout(height=250, margin=dict(t=5,b=5,l=5,r=5), xaxis_visible=False,
                      yaxis=dict(visible=False, autorange="reversed", scaleanchor="x"))
    st.plotly_chart(fig, key="e6_pick", on_select=locate, selection_mode="points")
    left, right = st.columns(2)
    return (left.slider("West → east (%)", 0, 100, key="e6_x"),
            right.slider("North → south (%)", 0, 100, key="e6_y"))


def draw(base, trial):
    mask, point, _, after, _ = trial
    layer = st.radio("Map layer", ["Selected", "Before", "After", "Avoided"], horizontal=True)
    if layer == "Selected":
        z = np.where(base.valid, mask.astype(float), np.nan)
        colors, low, high = ["#d9e3df", "#107869"], 0, 1
        st.caption("Green marks selected cells. A cross marks the centre of a local patch.")
    elif layer == "Avoided":
        z = base.A-after
        high = max(np.nanmax(abs(z)), 1e-8)
        colors, low = ["#cd5624", "#e7ecec", "#107869"], -high
        st.caption("Green shows avoided loss. Orange shows additional loss. Units are t/ha/yr.")
    else:
        z = base.A if layer == "Before" else after
        colors, low, high = "YlOrRd", 0, np.nanpercentile([base.A, after], 98)
        st.caption(f"Shared scale up to {high:.1f} t/ha/yr. Hover for the exact values.")
    fig = go.Figure(go.Heatmap(z=z, colorscale=colors, zmin=low, zmax=high, hoverongaps=False,
                    customdata=np.dstack((base.A, after)), showscale=layer != "Selected",
                    hovertemplate="Row %{y}, column %{x}<br>%{customdata[0]:.2f} → %{customdata[1]:.2f} t/ha/yr<extra></extra>"))
    if point is not None:
        fig.add_scatter(x=[point[0]], y=[point[1]], mode="markers",
                        marker=dict(symbol="x", color="#16345a", size=12))
    fig.update_layout(height=320, showlegend=False, margin=dict(t=6,b=6,l=6,r=6),
                      xaxis_visible=False, yaxis=dict(visible=False, autorange="reversed", scaleanchor="x"))
    st.plotly_chart(fig)


def design():
    st.subheader("Where would you intervene?")
    saved = st.session_state.get("e5_trial")
    reference = None
    if saved and st.toggle("Use the saved Explore 5 trial", value=True):
        base, months = saved["base"], saved["months"][["R0", "R1", "C"]].copy()
        reference = saved.get("reference")
        source = "Explore 5 · " + saved["method"]
    else:
        base, months = lab.supplied()
        source = "Supplied Explore 5 example"
    st.caption(f"{source} · {base.origin} · {base.valid.sum()*base.ha:.3f} ha. "
               "Plan holds historical rainfall fixed. Test checks the same land under the scenario climate.")
    left, right = st.columns(2)
    place = left.selectbox("Location", lt.PLACES)
    area = right.slider("Area selected (%)", 0, 100, 20, 5)
    east, south = patch(base) if place == "Local patch" else (50, 50)
    use = st.selectbox("Land use or management", lt.USES)
    start, duration, ground = 3, 4, 75
    if use == "Extra cover":
        a, b = st.columns(2)
        start = lt.MONTHS.index(a.selectbox("First month", lt.MONTHS, index=2)) + 1
        duration = b.slider("Months of protection", 0, 12, 4)
        ground = st.slider("Extra ground cover (%)", 0, 100, 75, 5)
        active = [lt.MONTHS[(start-1+i)%12] for i in range(duration)]
        st.caption(f"Active months · {', '.join(active) or 'none'}. "
                   f"The teaching rule reduces soil exposure C by {ground*.9:.1f}% in those months.")
    elif use != "No change":
        st.caption(f"This example replaces exposure with C = {lt.PRESETS[use][0]:.2f} all year. "
                   "Soil, slope and support practices stay fixed.")
    plan = dict(place=place, area=area, east=east, south=south, use=use, start=start,
                duration=duration, ground=ground)
    trial = lab.evaluate(base, months, plan)
    stats = trial[-1]
    draw(base, trial)
    st.write(f"**{stats['treated_ha']:.3f} ha** account for **{stats['share_pct']:.1f}%** of original loss. "
             f"Local exposure changes by **{stats['new_C']/base.C-1:+.1%}**.")
    a, b = st.columns(2)
    a.metric("Avoided gross loss", f"{stats['avoided_t_yr']:+,.1f} t/yr")
    b.metric("Orchard reduction", f"{stats['reduction_pct']:+.2f}%")
    if stats["avoided_t_yr"] < 0:
        st.warning("Negative savings mean the change increases soil loss.")
    return base, months, reference, source, plan, trial


def budget(plan):
    return plan["use"] == "Extra cover" and plan["area"] <= 20 and plan["duration"] <= 4


def test(base, months, plan, trial):
    st.subheader("Can you meet the 20% target?")
    s = trial[-1]
    if not budget(plan):
        st.info("For this challenge, choose extra cover on at most 20% of the land for up to four months.")
    elif s["reduction_pct"] >= 20:
        st.success(f"Target reached at {s['reduction_pct']:.2f}%. Can you use less cover?")
    else:
        st.info(f"Still {20-s['reduction_pct']:.2f} percentage points to go. Try a different start month or location.")
    comparison = pd.DataFrame({p: lab.evaluate(base, months, dict(plan, place=p))[-1] for p in lt.PLACES}).T
    assert comparison.treated_ha.nunique() == 1
    st.write("**Same area and calendar, three locations**")
    st.dataframe(comparison[["treated_ha", "share_pct", "avoided_t_yr", "reduction_pct"]].rename(
        columns=dict(treated_ha="Area (ha)", share_pct="Loss share (%)", avoided_t_yr="Saved (t/yr)",
                     reduction_pct="Reduction (%)")).round(3))
    gap = comparison.at["Highest loss","avoided_t_yr"] - comparison.at["Local patch","avoided_t_yr"]
    st.caption(f"Highest loss minus local patch · {gap:+,.1f} t/yr saved. "
               "The patch is centred unless you move it in Local patch.")
    m = trial[2]
    st.subheader("Will the same months still work?")
    share = s["share_pct"]
    gains = [share * r * (m.C-m.C_new) / (r @ m.C) for r in (m.R0, m.R1)]
    st.plotly_chart(bars(lt.MONTHS, *gains, "Percentage points", "Month", ("Historical", "Scenario")))
    st.write(f"The same cells and calendar reduce orchard loss by **{gains[0].sum():.2f}%** "
             f"under historical rain and **{gains[1].sum():.2f}%** under scenario rain. "
             "Each climate is compared with its own untreated orchard.")
    with st.expander("Find a feasible four-month window"):
        windows = lab.windows(base, months)
        st.write("This separate benchmark treats the highest-loss 20% under historical rain. "
                 "Each row starts four consecutive months. We test cover in steps of five percentage points.")
        st.dataframe(windows.round(2))
        st.caption("Out of reach means that even 100% extra ground cover misses the target.")
    return comparison


def decide(base, reference, source, plan, trial, comparison):
    st.subheader("Which plan would you recommend?")
    mask, _, table, _, stats = trial
    label = f"{plan['use']} · {plan['place']} · {plan['area']}%"
    if plan["use"] == "Extra cover":
        label += f" · {plan['ground']}% cover from {lt.MONTHS[plan['start']-1]} for {plan['duration']} months"
    st.write(f"**{label}**. Historical gross loss changes from **{stats['baseline_t_yr']:,.1f}** "
             f"to **{stats['scenario_t_yr']:,.1f} t/yr**.")
    pair = result = None
    if st.toggle("Test both locations with the reference and calibrated models"):
        try:
            pair = lab.models(base, table[["R0", "R1", "C"]], reference)
            result = lab.paired.compare(pair, lab.transition, plan)
        except ValueError as exc:
            st.warning(str(exc))
            pair = None
        if result is not None:
            st.caption("Using the calibration saved through Explore 5." if reference is not None else
                       "Using Test 9 practice calibration with simulated targets.")
            overlap = (result.codes == 3).sum()*pair.ha
            st.write(f"Each model selects **{result.masks[0].sum()*pair.ha:.3f} ha** on shared land. "
                     f"Both select **{overlap:.3f} ha** in common. Rows identify who selected the cells. "
                     "Columns show the reduction (%) estimated by each model.")
            values = result.table.reduction_pct.unstack("model")
            values["Minimum (%)"] = values.min(axis=1)
            values["Meets target within budget"] = budget(plan) & (values["Minimum (%)"] >= 20)
            st.dataframe(values.round(2))
    st.info("Would you choose scattered high-loss cells or one patch that is easier to manage? "
            "Explain the tonnes at stake and one practical constraint. These estimates cover gross "
            "sheet and rill erosion. Costs, sediment routing and tillage are outside the calculation.")
    signature = (source, base.origin, str(base.source), plan, stats, tuple(table.R0),
                 tuple(table.R1), tuple(table.C), pair is not None)
    if st.button("Save this plan for Explore 7", type="primary"):
        st.session_state["e6_plan"] = dict(base=base, mask=mask, months=table, plan=plan,
            label=label, signature=signature, archive=lab.archive(base, plan, trial, comparison, pair, result))
    frozen = st.session_state.get("e6_plan")
    if frozen:
        st.success(f"Saved in this session · {frozen['label']}")
        if frozen["signature"] != signature:
            st.warning("The saved plan differs from this trial. Save again to replace it.")
        st.download_button("Download maps, calendar and comparison", frozen["archive"],
                           "Montefrio_Transition_streamlit.zip", "application/zip")
    finish("Explore 6", "pages/28_E7_Combined_Impacts.py", "Next · Explore 7 · Combined climate and land use impacts")


def main():
    one, two, three, four = lesson_header("Explore 6", "Land use and cover transitions",
        "Can protecting one fifth of an orchard prevent one fifth of its soil loss?",
        "Montefrío · orchard management", ["Read", "Plan", "Test", "Decide"], "🌱")
    with one:
        read()
    with two:
        base, months, reference, source, plan, trial = design()
    with three:
        comparison = test(base, months, plan, trial)
    with four:
        decide(base, reference, source, plan, trial, comparison)


main()
