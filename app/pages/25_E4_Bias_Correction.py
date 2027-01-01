"""Explore 4 · Can daily corrections recover a storm peak?"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import bias_experiment as lab
import storm_experiment as storms
from lesson_ui import finish, lesson_header, predict

NAMES = {"Reference": "Reference", "Raw": "Raw model", "Mean": "Mean scaling",
         "Mapped": "Quantile mapping"}


@st.fragment
def read():
    st.subheader("A rain gauge reports 12 mm. What happened inside the hour?")
    predict("Which pattern has the higher peak half-hour rate?",
            {"A short burst": "", "Steady rain": "Add the three wettest consecutive bars.",
             "They must match": "The gauge only gives the total for the whole hour."},
            "A short burst", "Exactly. The same water can arrive in much less time.", "e4_guess")
    spread = st.slider("Spread the burst evenly across the hour (%)", 0, 100, 100, 10)
    p = np.array([0., 0., 12., 0., 0., 0.])
    q = p + (p.mean() - p) * spread / 100
    st.plotly_chart(storms.bars(np.arange(1, 7), p, q, "mm", "Ten-minute interval",
                                ("Short burst", "Your pattern")))
    a, b = [storms.rs.storm(v, 10) for v in (p, q)]
    st.write(f"Both deliver **12 mm**. The peak half-hour rate falls from **24** to "
             f"**{b['I30']:.1f} mm/h**. The contribution to rainfall erosivity (EI₃₀) "
             f"changes from **{a['EI30']:.1f}** to **{b['EI30']:.1f}**.")
    st.caption("In this example, a 12 mm storm counts only if at least 6.35 mm falls in "
               "15 minutes. This exercise stays separate from the Montefrío records.")


def fit():
    st.subheader("Give the model two ways to get rain wrong")
    previous = st.session_state.get("e3_rain")
    if previous and st.toggle("Use the frozen Explore 3 storms", value=True):
        pair = previous["pair"]
        w, b = previous["within"], previous["between"]
        source = "Explore 3"
    else:
        w, b = 25, 15
        pair = storms.simulate(w, b).pair
        source = "Supplied example"
    st.caption(f"{source} · Within {w}% · Between {b}% · The scenario stays out of the fit.")
    st.write("**Try this first.** Set the exponent to 1 and smoothing to 0%. "
             "Then move smoothing to 100%. Can you keep the daily average right and still lose the storm peaks?")
    left, right = st.columns(2)
    power = left.slider("Daily rainfall exponent", .7, 1., .75, .05,
                        help="At 1 the model keeps 80% of every daily total. Lower values compress heavy days more.")
    smooth = right.slider("Spread rain within each hour (%)", 0, 100, 60, 10,
                          help="At 100% each ten-minute interval gets one sixth of the hourly rain.")
    tolerance = st.slider("Acceptable error in mean annual erosivity R (%)", 0, 30, 10, 1)
    run = lab.calculate(pair, power, smooth / 100)
    st.subheader("Fit on 2020–2022 only")
    st.write(f"The historical mean was **{run.training:.3f} mm/day**. The artificial model gives "
             f"**{run.raw:.3f} mm/day**. Both corrections use the same three years.")
    st.write(f"**Mean scaling** multiplies every reading by **{run.fit['factor']:.3f}**. "
             "**Quantile mapping** matches light days with light days and heavy days with heavy days.")
    x = np.linspace(0, run.fit["x"][-1], 100)
    fig = go.Figure()
    for name, y, dash in [("Unchanged", x, "dot"), ("Mean scaling", x * run.fit["factor"], "dash"),
                          ("Quantile mapping", lab.cl.map_daily(x, run.fit), "solid")]:
        fig.add_scatter(x=x, y=y, name=name, mode="lines", line_dash=dash)
    fig.update_layout(xaxis_title="Raw model (mm/day)", yaxis_title="After correction (mm/day)",
                      legend_orientation="h", height=310, margin=dict(t=5, b=5))
    st.plotly_chart(fig)
    st.caption("Both methods multiply all intervals on a given day by the same number. "
               "Test uses these fitted rules unchanged. Moving a control starts a new experiment.")
    return run, dict(source=source, within=w, between=b, exponent=power,
                     smoothing_fraction=smooth / 100, tolerance_pct=tolerance)


def test(run, settings):
    st.subheader("Check the two years left out of the fit")
    record = st.radio("2023–2024 rainfall", ["Historical", "Explore 3 scenario"], horizontal=True)
    key = "validation" if record == "Historical" else "scenario"
    frame, scores = run.frames[key], run.scores[key]
    method = st.selectbox("Compare with the reference", ["Mapped", "Mean", "Raw"], format_func=NAMES.get)
    err = 100 * (scores.loc[method] / scores.loc["Reference"] - 1)
    for col, field, title in zip(st.columns(3), ["mm/day", "Wet P95", "Mean R"],
                                 ["Daily mean", "Heavy wet days", "Annual erosivity"]):
        col.metric(title, f"{err[field]:+.1f}%")
    passed = abs(err["Mean R"]) <= settings["tolerance_pct"] + 1e-9
    (st.success if passed else st.warning)(
        f"{NAMES[method]} is {'inside' if passed else 'outside'} your ±{settings['tolerance_pct']}% "
        f"limit for R. Reference {scores.loc['Reference','Mean R']:,.1f} → "
        f"estimate {scores.loc[method,'Mean R']:,.1f} MJ mm ha⁻¹ h⁻¹ yr⁻¹.")
    st.caption("Positive errors mean overestimation. Heavy rain is the 95th percentile of days "
               "with at least 1 mm in each series.")
    st.subheader("Find the missing peak")
    days = lab.rb.daily(frame)
    dates = days.Reference.nlargest(20).index
    date = st.selectbox("Inspect one of the 20 rainiest days", list(dates),
                        format_func=lambda d: f"{d:%d %b %Y} · {days.at[d,'Reference']:.1f} mm")
    day = frame.loc[date:date + pd.Timedelta(minutes=1430)]
    st.plotly_chart(storms.bars(day.index, day.Reference, day[method], "mm", "Time · ten-minute readings",
                                ("Reference", NAMES[method])))
    peak = day.rolling(3).sum().max() * 2
    st.write(f"**Daily rain** {days.at[date,'Reference']:.2f} → {days.at[date,method]:.2f} mm. "
             f"**Highest half-hour rate inside this day** {peak.Reference:.1f} → {peak[method]:.1f} mm/h.")
    with st.expander("Compare all four records and inspect the upper tail"):
        st.dataframe(scores.rename(index=NAMES).round(3))
        st.caption("Wet % counts days with at least 1 mm. Max I30 is the highest storm half-hour "
                   "rate in mm/h. Retained counts storms contributing to R.")
        qs = np.linspace(.5, .995, 100)
        fig = go.Figure()
        for col, dash in zip(days, ["solid", "dot", "dash", "dashdot"]):
            fig.add_scatter(x=qs * 100, y=days[col].quantile(qs), name=NAMES[col],
                            mode="lines", line_dash=dash)
        fig.update_layout(xaxis_title="Percentile of all days", yaxis_title="mm/day",
                          height=320, legend_orientation="h", margin=dict(t=5, b=5))
        st.plotly_chart(fig)
        count = (days.Raw > run.fit["x"][-1] + 1e-10).sum()
        st.write(f"At the 98th percentile, rainfall changes from {days.Reference.quantile(.98):.2f} "
                 f"to {days[method].quantile(.98):.2f} mm/day. On **{count} days** raw rain exceeds "
                 "the training range. Mapping then uses the ratio at the largest training value.")


def decide(run, settings):
    st.subheader("Would you use this correction for erosion planning?")
    st.write("Compare each scenario with its own historical estimate in 2023–2024. "
             "The reference change is known because we constructed the scenario.")
    table = pd.DataFrame({"Historical R": run.scores["validation"]["Mean R"],
                          "Scenario R": run.scores["scenario"]["Mean R"],
                          "Change (%)": run.change, "Error (points)": run.change - run.change.Reference})
    st.dataframe(table.rename(index=NAMES).round(2))
    method = st.radio("Which series would you carry forward?", ["Mapped", "Mean", "Raw", "Reference"],
                      format_func=NAMES.get, horizontal=True)
    error = 100 * (table.at[method,"Historical R"] / table.at["Reference","Historical R"] - 1)
    st.write(f"**{NAMES[method]}** gives a historical R error of **{error:+.1f}%** and "
             f"a scenario change of **{run.change[method]:+.1f}%** against "
             f"**{run.change.Reference:+.1f}%** for the reference.")
    if method == "Reference":
        st.caption("This is the teaching benchmark. The true future rainfall would be unknown in practice.")
    elif abs(error) > settings["tolerance_pct"] + 1e-9:
        st.warning("Historical R misses your tolerance. Explain the risk before using this series.")
    st.info("A similar percentage change can hide large errors in both estimates. "
            "Which ten-minute observations would you ask for before advising a grower?")
    if st.button("Save comparison for Explore 5", type="primary"):
        with st.spinner("Checking monthly storm sums and packing the comparison…"):
            st.session_state["e4_bias"] = lab.package(run, settings, method)
    saved = st.session_state.get("e4_bias")
    if saved:
        st.success(f"Saved in this session · {NAMES[saved['method']]} · {saved['settings']['source']}")
        if saved["settings"] != settings or saved["method"] != method:
            st.warning("The saved comparison differs from your current settings. Save again to replace it.")
        st.download_button("Download saved comparison", saved["archive"], "Montefrio_Bias_streamlit.zip",
                           "application/zip")
    finish("Explore 4", "pages/26_E5_Climate_Loss.py", "Next · Explore 5 · Changing climate and soil loss")


def main():
    one, two, three, four = lesson_header(
        "Explore 4", "Bias correction of rainfall scenarios",
        "If we fix daily rainfall, can we trust the estimate of erosion?",
        "Montefrío · 2020–2024", ["Read", "Fit", "Test", "Decide"], "🌧️")
    with one:
        read()
    with two:
        run, settings = fit()
    with three:
        test(run, settings)
    with four:
        decide(run, settings)


main()
