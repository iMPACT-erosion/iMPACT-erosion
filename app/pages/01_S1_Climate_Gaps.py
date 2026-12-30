"""Start 1 · Predict, experiment, check the evidence and make a decision."""
from __future__ import annotations

from calendar import month_name

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from weather_sandbox import weather_lab

from ui import PALETTE, ROOT, clean_plotly
from lesson_ui import finish, lesson_header, predict
from climate_experiment import export_weather, fill_weather, hidden_sample, week_diagram
from iMPACTools import weather_lab as lab


@st.cache_data(show_spinner="Reading the Montefrío weather station records…")
def _load_weather():
    raw = lab.read_weather(ROOT / "Case_studies" / "Montefrio")
    return raw, lab.parameters(raw)


@st.cache_data(show_spinner=False, max_entries=8)
def _check(raw, stride, seed):
    return hidden_sample(raw, stride, seed)


@st.cache_data(show_spinner=False, max_entries=3)
def _download(raw, filled, seed):
    return export_weather(raw, filled, seed)


def next_run():
    st.session_state.climate_seed = st.session_state.climate_seed % 100 + 1


def discover(raw):
    week = raw.loc["1996-01-07":"1996-01-13", "rain"]
    diagram, question = st.columns([1.45, 1], gap="medium")
    with diagram:
        st.image(week_diagram(week), use_container_width=True)
        st.caption("One rain gauge over seven days. The numbers below the tubes are daily totals in millimetres.")
        with st.expander("Read the seven values as text"):
            for day, value in week.items():
                reading = "Missing" if pd.isna(value) else f"{value:g} mm"
                st.write(f"{day:%d January} · {reading}")
    with question:
        st.subheader("Which day was dry?", anchor=False)
        predict("Pick the date with evidence of no rain.", {
            "8 January": "The question mark means the reading is missing. Look for a measured zero.",
            "11 January": "The gauge recorded 21.4 mm that day. Look for the empty tube with a reading.",
            "13 January": "",
        }, "13 January", "Yes. The station recorded 0 mm. On 8 January the weather is unknown.", "weather_guess")
    st.subheader("How often did this happen?", anchor=False)
    a, b, c = st.columns(3)
    a.metric("Recorded dry days", f"{raw.rain.eq(0).sum():,}")
    b.metric("Missing rain readings", f"{raw.rain.isna().sum():,}")
    c.metric("Missing temperatures", f"{raw.temp.isna().sum():,}")
    observed = raw.rain.dropna()
    st.write(f"Across the whole record, **{observed.gt(0).mean():.1%}** of days with readings were wet. "
             f"Counting every gap as dry would bring this down to **{raw.rain.gt(0).mean():.1%}**.")
    st.info("Next · Open **2 · Fill**. Would a missing January day be as likely to get rain as a July day?")


def daily_chart(observed, simulated, key):
    unit = "mm" if key == "rain" else "°C"
    figure = go.Figure()
    for label, colour, days, symbol in [
        ("Recorded", PALETTE["deep_teal"], observed.notna(), "circle"),
        ("Simulated", PALETTE["accent"], observed.isna(), "diamond"),
    ]:
        values = simulated[days]
        if values.empty:
            continue
        x = values.index.day
        hover = f"Day %{{x}} · {label}<br>%{{y:.2f}} {unit}<extra></extra>"
        if key == "rain":
            figure.add_bar(x=x, y=values, marker_color=colour, name=label, showlegend=False,
                           hovertemplate=hover, width=.68)
        figure.add_scatter(x=x, y=values, mode="markers", name=label,
                           marker=dict(size=8, symbol=symbol, color=colour), hovertemplate=hover)
    figure.update_layout(legend=dict(orientation="h", y=1.03, yanchor="bottom"),
                         xaxis=dict(title="Day of month", range=[.3, len(observed)+.7], dtick=3, tick0=1),
                         yaxis=dict(title="Rainfall (mm)" if key == "rain" else "Temperature (°C)"))
    return clean_plotly(figure, 315)


def experiment(raw, params):
    st.subheader("Fill a gap in the record", anchor=False)
    st.write("Start in January 1996. Try another possible weather record and watch the diamonds. "
             "Only missing readings can change.")
    left, middle, right = st.columns(3)
    month = left.selectbox("Month", range(1, 13), format_func=month_name.__getitem__)
    year = middle.selectbox("Year", sorted(raw.index.year.unique()))
    variable = right.selectbox("Show", ["Rainfall", "Temperature"])
    key = "rain" if variable == "Rainfall" else "temp"
    controls, action = st.columns(2, vertical_alignment="bottom")
    seed = int(controls.number_input("Run number", 1, 100, 42, key="climate_seed",
                                    help="Return to the same number to reproduce a simulation."))
    action.button("Try another run", on_click=next_run)
    filled = fill_weather(raw, params, seed)
    monthly = raw.index.month == month
    focus = monthly & (raw.index.year == year)
    observed = raw.loc[focus, key]
    simulation = filled.loc[focus, key]
    missing = observed.isna()
    st.plotly_chart(daily_chart(observed, simulation, key), use_container_width=True,
                    config={"displayModeBar": False})
    if not missing.any():
        years = raw.index[monthly & raw[key].isna()].year.unique()
        hint = f"Try {month_name[month]} {years[0]}." if len(years) else "Try January 1996."
        st.info(f"Every day here has a reading. Changing runs leaves this month untouched. {hint}")
    else:
        if key == "rain":
            text = (f"The gauge recorded **{observed.sum():.1f} mm** on the other days. "
                    if observed.notna().any() else "This month has no recorded rain values. ")
            text += (f"The model adds **{simulation[missing].sum():.1f} mm** across {missing.sum()} gaps. "
                     f"Estimated monthly total **{simulation.sum():.1f} mm**.")
        else:
            text = (f"The model fills **{missing.sum()}** temperatures. "
                    f"The completed month averages **{simulation.mean():.1f} °C**.")
        st.write(text)
        with st.expander("Compare the missing days across three runs"):
            runs = [seed, seed % 100 + 1, (seed + 1) % 100 + 1]
            table = {f"Run {n}": fill_weather(raw, params, n).loc[observed.index[missing], key]
                     for n in runs}
            comparison = pd.DataFrame(table)
            comparison.index = comparison.index.strftime("%d %b %Y")
            st.caption("Rainfall in mm" if key == "rain" else "Temperature in °C")
            st.dataframe(comparison.round(2), use_container_width=True)
    st.subheader(f"What is typical for {month_name[month]}?", anchor=False)
    p = params.loc[month]
    st.write(f"Across all years, **{p.p_wet:.1%}** of recorded days in this month were wet. "
             f"Daily temperature averaged **{p['mean']:.1f} °C**. "
             f"Run {seed} adds **{filled.loc[monthly & raw.rain.isna(), 'rain'].sum():.1f} mm** "
             f"over all **{raw.loc[monthly, 'rain'].isna().sum()}** missing rain readings for this month.")
    with st.expander("Experiment with the weather model"):
        weather_lab(raw.loc[monthly], p, month, int(focus.sum()))
    with st.expander("Compare all twelve months"):
        table = params.rename(columns={"mean": "Mean °C", "sd": "SD °C", "p_wet": "Wet days (%)",
                                       "shape": "Gamma shape", "scale": "Gamma scale"})
        table["Wet days (%)"] *= 100
        table[["Rain gaps", "Temperature gaps"]] = raw.isna().groupby(raw.index.month).sum()
        table.index = [month_name[m] for m in table.index]
        st.dataframe(table.round(3), use_container_width=True)
    st.info("Next · Open **3 · Test**. Can a plausible monthly total hide errors on individual days?")
    return seed, filled


def investigate(raw, seed):
    st.subheader("Hide readings you know", anchor=False)
    st.write("We set aside some recorded days, fit the model again without them and compare its "
             "estimates with the hidden readings. Real gaps are excluded from this test.")
    a, b = st.columns(2)
    stride = a.selectbox("Hide one reading in every", [5, 10, 20], index=1)
    variable = b.radio("Check", ["Rainfall", "Temperature"], horizontal=True)
    key = "rain" if variable == "Rainfall" else "temp"
    sample = _check(raw, stride, seed)[key]
    st.caption(f"Run {seed} · {len(sample):,} hidden readings across 1996–2021. Change the run in step 2.")
    rain = key == "rain"
    unit = "mm" if rain else "°C"
    error = sample.Simulated - sample.Observed
    c1, c2, c3 = st.columns(3)
    c1.metric("Recorded daily mean", f"{sample.Observed.mean():.2f} {unit}")
    c2.metric("Simulated daily mean", f"{sample.Simulated.mean():.2f} {unit}")
    c3.metric("Mean absolute error", f"{error.abs().mean():.2f} {unit}",
              help="Average size of a daily error, regardless of its direction.")
    if rain:
        wet = sample > 0
        missed = (wet.Observed & ~wet.Simulated).sum()
        st.write(f"The gauge recorded rain on **{wet.Observed.mean():.1%}** of these dates. "
                 f"The model made **{wet.Simulated.mean():.1%}** wet, yet missed "
                 f"**{missed} of {wet.Observed.sum()}** actual wet days.")
    else:
        st.write(f"On **{(error.abs() > 5).sum()}** dates, the estimate missed the measured temperature by more than 5 °C.")
    st.markdown("**Compare the same days**")
    year = st.selectbox("Year to inspect", sorted(sample.index.year.unique()), key="check_year")
    part = sample[sample.index.year == year]
    fig = go.Figure()
    for name, colour in [("Observed", PALETTE["deep_teal"]), ("Simulated", PALETTE["accent"])]:
        fig.add_bar(x=part.index, y=part[name], name=name, marker_color=colour,
                    hovertemplate="%{x|%d %b} · %{y:.1f} " + unit + "<extra>" + name + "</extra>")
    fig.update_layout(barmode="group", xaxis=dict(tickformat="%b"), yaxis_title=unit,
                      legend=dict(orientation="h", y=1.03, yanchor="bottom"))
    st.plotly_chart(clean_plotly(fig, 310), use_container_width=True, config={"displayModeBar": False})
    worst = (part.Observed - part.Simulated).abs().idxmax()
    st.write(f"On **{worst:%d %B %Y}**, the station measured **{part.loc[worst, 'Observed']:.1f} {unit}** "
             f"and the model gave **{part.loc[worst, 'Simulated']:.1f} {unit}**. "
             "What would you lose by looking only at the two means?")
    st.info("Next · Open **4 · Decide**. A grower wants to know what happened during a gap.")


def decide(raw, filled, seed):
    st.subheader("What can you tell the grower?", anchor=False)
    st.write("A grower asks whether a storm on 8 January 1996 caused erosion in the orchard.")
    day = filled.loc["1996-01-08", "rain"]
    st.write(f"Run {seed} gives **{day:.2f} mm** on that date. The gauge reading is missing.")
    predict("Which advice would you give?", {
        "Use this run as proof of what happened.": "Try a different run. Could the weather in 1996 really change?",
        "Check nearby gauges and field evidence first.": "",
        "Assume every missing day was dry.": "A missing reading leaves both wet and dry weather possible.",
    }, "Check nearby gauges and field evidence first.",
       "Exactly. The model gives a possible daily value. A storm investigation needs independent evidence "
       "and rainfall intensity within the day.", "weather_advice")
    with st.expander("Save a completed weather record"):
        st.write(f"Run {seed} fills all gaps in the full record, including "
                 f"**{filled.loc[raw.rain.isna(), 'rain'].sum():,.1f} mm** of simulated rain. "
                 "The month and year selectors only change your view. The test in step 3 never replaces readings.")
        st.caption("The ZIP contains two Excel files and a run summary. A TRUE value in the generated "
                   "column marks each estimate. Extract the folder into iMPACT-Start/results for the notebooks.")
        # Avoid building two large workbooks on every slider change.
        if st.checkbox("Prepare the download", key=f"prepare_climate_{seed}"):
            st.download_button("Download rain and temperature", _download(raw, filled, seed),
                               file_name=f"Montefrio_Climate_{seed}.zip", mime="application/zip")
    finish("Start 1", "pages/02_S2_Fill_Sinks.py", "Next · Start 2 · Find hollows where water collects")


def main():
    read, fill, test, choose = lesson_header(
        "Start 1", "Fill gaps in a weather record",
        "Did it stay dry, or did the rain gauge stop recording? Learn to tell the difference "
        "and see how much you can trust a simulated day.",
        "Montefrío · 1996–2021", ["Read", "Fill", "Test", "Decide"], "🌦️",
    )
    raw, params = _load_weather()
    with read:
        discover(raw)
    with fill:
        seed, filled = experiment(raw, params)
    with test:
        investigate(raw, seed)
    with choose:
        decide(raw, filled, seed)
    with st.expander("About the data and their limits"):
        st.write("These daily records come from the Montefrío teaching dataset. "
                 "We flag negative rain and temperatures outside −30 to 55 °C as gaps. "
                 "This screening rule is specific to the exercise. A wet day has more than 0 mm.")
        st.write("The test hides regularly spaced observations. Long outages or failures during "
                 "extreme storms may be harder to reconstruct. A filled daily series cannot recover "
                 "the wettest half hour of a storm.")


if __name__ == "__main__":
    main()
