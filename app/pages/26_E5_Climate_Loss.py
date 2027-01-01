"""Explore 5 · Climate timing and gross soil loss in Montefrío."""
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import baseline_experiment as land
import seasonal_loss_experiment as lab
from iMPACTools import climate_comparison as paired
from lesson_ui import finish, lesson_header, predict
from storm_experiment import bars
from ui import ROOT

SITE = ROOT / "Case_studies" / "Montefrio"
LABELS = {"Reference": "Reference", "Mean": "Mean scaling", "Raw": "Raw model",
          "Mapped": "Quantile mapping", "Manual": "Manual experiment"}


@st.fragment
def read():
    st.subheader("One orchard, two seasons")
    st.write("Imagine 100 units of rainfall erosivity (R). Half arrive while plants protect the soil. "
             "The rest arrive when the soil is more exposed. A larger cover factor (C) means less protection.")
    predict("What happens if storms move into the exposed season?",
            {"More soil is lost": "", "Nothing changes": "Multiply each season’s R by its own C.",
             "Less soil is lost": "Exposed soil has the larger C."},
            "More soil is lost", "Each unit of erosivity has four times the weight in the exposed season.",
            "e5_guess")
    share = st.slider("Share of erosivity during the exposed season (%)", 0, 100, 75, 5)
    before = np.array([3., 12.])
    after = np.array([(100-share)*.06, share*.24])
    st.plotly_chart(bars(["Protected · C 0.06", "Exposed · C 0.24"], before, after,
                         "R × C", "Season", ("Even split", "Your split")))
    st.write(f"Annual R stays at **100**. Combined exposure goes from **15 to {after.sum():.1f}**. "
             f"With other factors fixed, gross soil loss changes by **{after.sum()/15-1:+.1%}**.")
    st.caption("This small example is independent of the Montefrío experiment in Shift.")


def inputs():
    saved = st.session_state.get("e4_bias")
    live = st.session_state.get("e2_land")
    if live and st.toggle("Use the last Montefrío baseline from Explore 2", value=True):
        base, reference = live
    else:
        base, reference = land.disk(SITE), None
    st.caption(f"{base.origin} · {base.valid.sum()*base.ha:.3f} ha · baseline R {base.R:.1f} · C {base.C:.4f}")
    options = ["Explore 4 example", "Manual experiment"]
    if saved:
        options.insert(0, "Saved Explore 4 comparison")
    source = st.selectbox("Rainfall source", options)
    if source == "Manual experiment":
        hist = np.array([10, 9, 8, 6, 4, 2, 1, 2, 7, 15, 19, 17], dtype=float)
        weather = {("Manual", k): hist for k in ("validation", "scenario")}
        method = "Manual"
        st.caption("Illustrative monthly pattern. At zero shift and a multiplier of one the maps match.")
    else:
        linked = source == "Saved Explore 4 comparison"
        params = saved["settings"] if linked else dict(within=25, between=15, exponent=.75, smoothing_fraction=.6)
        weather = (saved.get("profiles") or {(saved["method"], k): v for k, v in saved["monthly"].items()}
                   if linked else lab.example())
        names = [name for name, key in weather if key == "validation"]
        method = st.selectbox("Rainfall series", names, index=names.index(saved["method"]) if linked else 0,
                              format_func=LABELS.get)
        source += (f" · Within {params['within']}% · Between {params['between']}% · "
                   f"exponent {params['exponent']:.2f} · smoothing {params['smoothing_fraction']:.0%}")
        st.caption(f"{source} · 2023–2024. Each storm contributes to its starting month. "
                   "We apply relative changes to the baseline R.")
    return base, reference, weather, method, source


def shift():
    st.subheader("When do erosive storms arrive?")
    base, reference, weather, method, source = inputs()
    manual = method == "Manual"
    fixed = st.toggle("Keep annual R fixed", value=False)
    scale = st.slider("Annual erosivity multiplier", .7, 1.5, 1., .05) if manual and not fixed else 1.
    move = st.slider("Move the scenario by months · positive means later", -6, 6, 2 if manual else 0)
    calendars = {"November–February · 75% ground cover": None, "Same exposure all year": "flat"}
    for path in sorted((ROOT/"iMPACT-Start"/"results").glob("Montefrio_CP_*/calendar.csv")):
        calendars[path.parent.name] = path
    calendar = st.selectbox("Cover calendar", list(calendars))
    path = calendars[calendar]
    shape = np.ones(12) if path == "flat" else lab.climate.calendar(path)
    simulate = partial(lab.simulate, weather, shape)
    plan = dict(method=method, shift=move, fixed=fixed, scale=scale)
    months, stats, _ = simulate(base=base, threshold=25, **plan)
    fig = bars(months.index, months.R0, months.R1, "Monthly R", "Month", ("Baseline", "Scenario"))
    fig.add_scatter(x=months.index, y=months.C, name="Exposure C", mode="lines+markers",
                    yaxis="y2", line_color="#16976b")
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", rangemode="tozero", title="C"),
                      height=340, margin=dict(r=45))
    st.plotly_chart(fig)
    st.write(f"**Annual R** {months.R0.sum():.1f} → {months.R1.sum():.1f}. "
             f"**Exposure C** ranges from {months.C.min():.3f} to {months.C.max():.3f}. "
             "December wraps into January.")
    for col, field, title in zip(st.columns(3), ["baseline_t_yr", "annual_only_t_yr", "scenario_t_yr"],
                                 ["Baseline", "Annual R only", "Monthly R × C"]):
        col.metric(title, f"{stats[field]:,.1f} t/yr")
    st.info(f"Accounting for timing changes the annual estimate by **{stats['timing_effect_t_yr']:+,.1f} t/yr**. "
            "Try fixing annual R and shifting the storms. Then repeat with the same exposure all year.")
    st.caption("Each calendar is scaled to preserve the original rainfall-weighted C. "
               "The two landscapes share the same management. The experiment isolates changes in rainfall.")
    sources = dict(rain_source=source, calendar_source=calendar, years="Illustrative" if manual else "2023-2024")
    return base, reference, simulate, plan, sources, weather


def test(base, simulate, plan):
    st.subheader("Where would you inspect the orchard?")
    threshold = st.slider("Flag cells losing more than this rate (t/ha/yr)", 1, 150, 25)
    plan = dict(plan, threshold=threshold)
    trial = simulate(base=base, **plan)
    months, stats, after = trial
    crossing = (after > threshold).astype(int) - (base.A > threshold).astype(int)
    layer = st.radio("Map", ["Crossings", "Baseline", "Scenario"], horizontal=True)
    if layer == "Crossings":
        z = np.where(base.valid, crossing, np.nan)
        colors, low, high = ["#1684ae", "#d8dfe1", "#d65928"], -1, 1
        st.caption("Orange moves above the threshold · blue moves back below or onto it · grey stays on the same side.")
    else:
        z = base.A if layer == "Baseline" else after
        colors, low, high = "YlOrRd", 0, np.nanpercentile([base.A, after], 98)
        st.caption(f"Both maps use the same scale, from 0 to {high:.1f} t/ha/yr. Hover for exact rates.")
    fig = go.Figure(go.Heatmap(z=z, zmin=low, zmax=high, colorscale=colors, hoverongaps=False,
                    showscale=layer != "Crossings", customdata=np.dstack([base.A, after]),
                    hovertemplate="Row %{y}, column %{x}<br>%{customdata[0]:.2f} → %{customdata[1]:.2f} t/ha/yr<extra></extra>"))
    fig.update_layout(height=345, xaxis_visible=False, yaxis=dict(visible=False, autorange="reversed",
                      scaleanchor="x"), margin=dict(t=5, b=5, l=5, r=5))
    st.plotly_chart(fig)
    st.write(f"Area above the threshold goes from **{stats['before_ha']:.3f} to {stats['after_ha']:.3f} ha**. "
             f"Newly above **{(crossing>0).sum()*base.ha:.3f} ha** · back at or below "
             f"**{(crossing<0).sum()*base.ha:.3f} ha**.")
    delta = months.delta_t_yr
    if delta.abs().max() > 1e-8:
        peak = delta.abs().idxmax()
        st.write(f"**{peak}** contributes the largest absolute monthly change ({delta[peak]:+,.2f} t/yr).")
    else:
        st.write("No month changes its contribution.")
    with st.expander("Check the monthly calculation"):
        st.write("Multiply each month’s erosivity (R0 or R1) by exposure C. The ratio of the two "
                 "annual sums scales every baseline cell. The last column gives the change in tonnes per year.")
        st.dataframe(months.round(4))
    return plan, trial


def decide(base, reference, simulate, plan, trial, sources, weather):
    st.subheader("Would the same land need attention under another model?")
    stats = trial[1]
    st.write(f"**{LABELS[plan['method']]}** · annual gross loss changes by **{stats['change_pct']:+.1f}%** "
             f"on **{base.valid.sum()*base.ha:.3f} ha**. The threshold is a teaching choice. "
             "Gross hillslope erosion does not measure sediment delivered to the outlet.")
    comparison = pd.DataFrame([simulate(base=base, **dict(plan, method=name))[1]
                               for name, key in weather if key == "validation"]).set_index("method")
    if len(comparison) > 1:
        st.write("**Same shift and calendar, different rainfall corrections**")
        st.dataframe(comparison[["annual_only_t_yr", "scenario_t_yr", "change_pct", "after_ha"]]
                     .rename(index=LABELS).round(2))
    if st.toggle("Compare reference and calibrated maps"):
        if reference is None:
            ref, cal = base, land.disk(SITE, "Practice")
            st.caption("Test 9 practice calibration uses simulated targets. Select a calibrated "
                       "Montefrío model in Explore 2 to compare your own fit.")
        else:
            ref, cal = reference, base
            st.caption(f"Explore 2 calibration · {cal.origin} · {cal.source}")
        if any(ref.grid[k] != cal.grid[k] for k in ("crs", "transform", "width", "height")):
            st.warning("Choose aligned Montefrío grids in Explore 2.")
        else:
            pair = SimpleNamespace(models=(ref, cal), mask=ref.valid & cal.valid)
            if all(x.A[pair.mask].sum() > 0 for x in pair.models):
                result = paired.compare(pair, simulate, plan)
                st.dataframe(result.table.round(3))
                different = np.isin(result.flags, [1, 2]).sum()*ref.ha
                st.write(f"On **{pair.mask.sum()*ref.ha:.3f} shared ha**, the models disagree about "
                         f"**{different:.3f} ha** above the threshold. Similar percentages can hide "
                         "different starting losses. Try another threshold in Test.")
            else:
                st.warning("Both maps need positive loss on shared cells.")
    st.info("Which month and location would you prioritise for extra ground cover? "
            "Use the monthly change and the flagged area to explain your choice.")
    signature = (str(base.source), base.origin, base.R, base.C, base.P, stats, sources)
    if st.button("Save this trial for Explore 6", type="primary"):
        st.session_state["e5_trial"] = dict(signature=signature, base=base, reference=reference, months=trial[0],
                                            scenario=trial[2], method=LABELS[plan["method"]],
                                            archive=lab.archive(base, trial, comparison, sources))
    saved = st.session_state.get("e5_trial")
    if saved:
        st.success(f"Saved in this session · {saved['method']} · {saved['base'].origin}")
        if saved["signature"] != signature:
            st.warning("The saved trial differs from this one. Save again to replace it.")
        st.download_button("Download saved maps and monthly results", saved["archive"],
                           "Montefrio_Climate_streamlit.zip", "application/zip")
    finish("Explore 5", "pages/27_E6_Land_Transitions.py", "Next · Explore 6 · Land use and cover transitions")


def main():
    one, two, three, four = lesson_header("Explore 5", "Changing climate and soil loss",
        "Can the orchard lose more soil even when annual rainfall erosivity stays the same?",
        "Montefrío · seasonal exposure", ["Read", "Shift", "Test", "Decide"], "🌦️")
    with one:
        read()
    with two:
        try:
            base, reference, simulate, plan, sources, weather = shift()
        except (ValueError, KeyError, OSError) as exc:
            st.warning(f"Check the selected calendar or baseline. {exc}")
            return
    with three:
        plan, trial = test(base, simulate, plan)
    with four:
        decide(base, reference, simulate, plan, trial, sources, weather)


main()
