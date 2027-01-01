"""Start 6 · Compare bursts of rain and build an annual R estimate."""
import numpy as np
import streamlit as st
import lesson_factors as exchange

from ui import ROOT
from lesson_ui import finish, lesson_header, predict
from iMPACTools.erosivity import SOURCES, read_record, storm
from erosivity_experiment import (analyse, comparison, daily_proxy, design, export,
                                  hyetograph, window_diagram)

CASES = ROOT / "Case_studies"
EVENT_UNIT = "MJ mm ha⁻¹ h⁻¹"
ANNUAL_UNIT = EVENT_UNIT + " yr⁻¹"


@st.cache_data(max_entries=3, show_spinner="Checking the rainfall calendar and finding storms…")
def load_record(label):
    site, file, step = SOURCES[label]
    rain = read_record(CASES / site / "climate" / file, step)
    return rain, *analyse(rain, step)


@st.cache_data(show_spinner="Checking the separate Montefrío daily series…")
def monthly_record():
    return daily_proxy(CASES / "Montefrio")


@st.fragment
def read():
    st.subheader("Find the wettest half hour", anchor=False)
    st.write("The gauge caught 17 mm in 40 minutes. Each bar holds ten minutes of rain. "
             "Slide the orange window to compare the two possible half hours.")
    left, right = st.columns([1.1, 1], gap="medium")
    with right:
        apart = st.toggle("Move the two biggest bursts apart")
        p = [8, 2, 1, 6] if apart else [2, 8, 6, 1]
        first = st.slider("Window starts at minute", 0, 10, 10, step=10) // 10
        amount = sum(p[first:first+3])
        info = storm(p, 10)
        st.write(f"**{amount} mm** in half an hour gives **{2*amount} mm/h**. "
                 "Multiply by two because an hour contains two half hours.")
        if np.isclose(2*amount, info["I30"]):
            st.success(f"You found the peak. I₃₀ is {info['I30']:.0f} mm/h.")
        else:
            st.info("The other window catches more rain. Move the slider to check.")
    with left:
        st.image(window_diagram(p, first), width="stretch",
                 alt=f"Ten-minute depths {p} mm. Selected window starts at minute {10*first}.")
        st.caption(f"The total stays at 17 mm. The storm’s energy also stays at {info['energy']:.2f} MJ/ha "
                   "because each ten-minute amount still occurs once.")
    predict("Two storms both bring 24 mm in two hours. Which is likely to be more erosive?",
            {"Steady rain": "Compare how much falls in the wettest half hour.",
             "Rain with a short, intense burst": "",
             "They must be equal": "The gauge total hides the order and intensity of the rain."},
            "Rain with a short, intense burst",
            "A burst raises the peak intensity and can give each millimetre more energy. Test it in Build.",
            "s6_predict")


@st.fragment
def build():
    st.subheader("Can you double erosivity with the same 24 mm?", anchor=False)
    st.write("The dotted line is steady rain at 12 mm/h for two hours. Move more of the same "
             "rain into minutes 30–60. At 25% the bars match the steady storm.")
    share = st.slider("Rain in the orange half hour (%)", 25, 100, 25, 5)
    _, base = design(25)
    p, trial = design(share)
    st.plotly_chart(hyetograph(p, 10, 30, reference=True), theme=None,
                    alt=f"{p[3:6].sum():.1f} of 24 mm falls in minutes 30–60. Peak {trial['I30']:.1f} mm/h.")
    ratio = trial["EI30"] / base["EI30"]
    a, b = st.columns(2)
    a.metric("Steady storm · EI₃₀", f"{base['EI30']:.1f}")
    b.metric("Your storm · EI₃₀", f"{trial['EI30']:.1f}", f"{ratio:.2f} × steady", delta_color="off")
    st.caption(f"Storm erosivity (EI₃₀) in {EVENT_UNIT}. This experiment never enters the annual record.")
    st.write(f"**{p[3:6].sum():.1f} mm** falls in the highlighted half hour. "
             f"Peak intensity goes from **12 to {trial['I30']:.1f} mm/h** and storm energy "
             f"from **{base['energy']:.2f} to {trial['energy']:.2f} MJ/ha**. Multiply them to get EI₃₀.")
    if ratio >= 2:
        st.success("Target reached. How low can you set the share and still double erosivity?")
    else:
        st.info("Try a stronger burst. Watch what happens to both energy and peak intensity.")
    st.caption("Next · In Test, check whether the rainiest storm also has the highest erosivity.")


def inspect_storms(rain, step, retained, years, label):
    if retained.empty:
        st.info("No storms passed both checks. Try another record.")
        return
    wet = retained.mm.idxmax()
    peak = retained.EI30.idxmax()
    st.write(f"The wettest storm began **{retained.loc[wet, 'start']:%d %b %Y at %H:%M}** "
             f"({retained.loc[wet, 'mm']:.1f} mm). "
             + ("It also tops the Brown–Foster erosivity ranking." if wet == peak
                else "A different storm tops the Brown–Foster erosivity ranking. Compare their peaks."))
    rank = st.radio("Rank storms by", ["Erosivity", "Rain depth", "Equation difference"], horizontal=True)
    scores = {"Erosivity": retained.EI30, "Rain depth": retained.mm,
              "Equation difference": (retained.EI30_log - retained.EI30).abs()}
    order = scores[rank].sort_values(ascending=False).index.tolist()
    def description(i):
        r = retained.loc[i]
        return f"{r.start:%d %b %Y · %H:%M} · {r.mm:.1f} mm"
    choice = st.selectbox("Inspect a storm · largest first", order, format_func=description,
                          key=f"s6_event_{label}_{rank}")
    row = retained.loc[choice]
    depths = rain.loc[row.start:row["last"]].to_numpy()
    start = int(row.peak_start) * step
    st.plotly_chart(hyetograph(depths, step, start), theme=None,
                    alt=f"Storm beginning {row.start}. Wettest half hour starts at minute {start}.")
    timing = "at the first wet reading" if start == 0 else f"**{start} minutes** after the first wet reading"
    st.write(f"The orange window begins {timing}. It contains **{row.I30/2:.2f} mm**, "
             f"giving an I₃₀ of **{row.I30:.1f} mm/h**.")
    st.write(f"Brown–Foster gives **{row.EI30:.1f}** and the logarithmic equation gives "
             f"**{row.EI30_log:.1f}** {EVENT_UNIT}. Both use the same peak.")
    if not years.loc[row.start.year, "usable"]:
        st.info("You can study this storm, but its year fails the annual record checks.")


def test():
    st.subheader("Which storms count?", anchor=False)
    st.write("Use a teaching record from Montefrío or a Córdoba gauge supplied with Santa Cruz. "
             "A gauge away from the orchard may miss a local downpour.")
    options = [key for key, (site, file, _) in SOURCES.items() if (CASES / site / "climate" / file).is_file()]
    label = st.selectbox("Rainfall record", options, index=None, placeholder="Choose a record to inspect")
    if label is None:
        st.info("Start with Montefrío. The first read may take a few seconds. "
                "Then try both Córdoba records and compare their usable years.")
        return None
    step = SOURCES[label][2]
    rain, events, years = load_record(label)
    retained = events.loc[events.bounded & events.eligible]
    st.write(f"**{len(retained)} of {len(events)}** candidate storms pass both checks. "
             f"**{int((~events.bounded).sum())}** have uncertain boundaries. "
             f"**{int((events.bounded & ~events.eligible).sum())}** fall below both rainfall thresholds.")
    with st.expander("How do we separate and filter storms?"):
        st.write("We require six observed dry hours on either side. Gaps interrupt a storm. "
                 "We retain storms with at least 12.7 mm in total or 6.35 mm in 15 minutes. "
                 "Within a gauge interval we assume a constant rate. A short storm is padded with "
                 "dry time when finding its wettest half hour.")
    inspect_storms(rain, step, retained, years, label)
    st.subheader("Which years can you use?", anchor=False)
    st.write("We add the retained storms by start year. Even one missing reading or an uncertain "
             "storm start excludes a year. A complete year with no qualifying storms counts as zero.")
    table = years.assign(missing=years.expected-years.observed,
                         status=np.where(years.usable, "Use", "Exclude"))
    st.dataframe(table[["status", "missing", "uncertain_starts", "rain_mm", "EI30_sum"]].rename(
        columns={"status":"Decision", "missing":"Missing readings", "uncertain_starts":"Uncertain starts",
                 "rain_mm":"Recorded mm", "EI30_sum":"Retained EI₃₀"}).round(1))
    st.caption("The last column includes partial sums for inspection. Only years marked Use contribute to R.")
    return label, events, years


@st.fragment
def monthly_lab():
    st.write("Imagine 600 mm in one year, divided evenly among the wet months. "
             "Keep the total fixed and change how many months receive rain.")
    months = st.slider("Wet months", 1, 12, 3)
    st.write(f"**{600/months:.1f} mm per wet month** gives a Modified Fournier Index (MFI) "
             f"of **{600/months:.1f} mm**. Spread the rain over all 12 months and the index is 50 mm.")
    st.caption("MFI adds the squared monthly depths and divides by annual rainfall. It cannot "
               "recover a storm’s wettest half hour. The ZIP includes a separate Montefrío daily "
               "example using the supplied gap fills. Its illustrative proxy scales 700 by each "
               "year’s MFI relative to complete years with at least 90% original coverage.")


def decide(record):
    st.subheader("Which R would you take to RUSLE?", anchor=False)
    if record is None:
        st.info("Choose a rainfall record in Test to compare energy equations and check whether you can report R.")
    else:
        label, events, years = record
        site, source, step = SOURCES[label]
        usable = years.loc[years.usable]
        st.write(f"**{label}** · {len(usable)} of {len(years)} calendar years usable.")
        model = st.radio("Energy equation for your report", ["Brown-Foster", "Logarithmic"], horizontal=True)
        if usable.empty:
            st.warning("No complete year passes both checks. Report individual storms only. "
                       "The annual R column will be blank. Try the Montefrío teaching record for a full example.")
        else:
            bf, log = usable.annual_R.mean(), usable.R_log.mean()
            chosen = bf if model == "Brown-Foster" else log
            st.write(f"Using **{model}** for **{', '.join(map(str, usable.index))}**, "
                     f"the mean R is **{chosen:,.1f} {ANNUAL_UNIT}**.")
            st.plotly_chart(comparison(usable), theme=None,
                            alt=f"Mean R for matched years. Brown–Foster {bf:.1f}, logarithmic {log:.1f}.")
            st.write(f"Mean R changes from **{bf:,.1f}** to **{log:,.1f}** {ANNUAL_UNIT} "
                     "when only the energy equation changes.")
            if chosen > 0:
                exchange.remember(site, "rain", "R", lambda: export(model, source, step, events, years, monthly_record()))
            if bf > 0 and log > 0:
                st.write(f"With all other RUSLE factors fixed, that switch changes predicted gross soil loss "
                         f"by **{log/bf-1:+.2%}**. Applying one R across the orchard preserves the ranking "
                         "of cells, but some may cross a loss threshold.")
            st.caption("This short record supports a classroom comparison. A long-term estimate needs "
                       "more years and a gauge representative of the orchard.")
        with st.expander("Why do the equations disagree?"):
            st.write("Brown–Foster approaches an upper limit smoothly as rainfall intensifies. "
                     "The logarithmic equation levels off above 76 mm/h. They assign different energy "
                     "to each millimetre. In Test, rank storms by equation difference to find the biggest shifts.")
        with st.expander("Save storm and annual tables"):
            st.write("The ZIP includes all candidate storms, the annual checks and a separate monthly proxy. "
                     "Only storms marked both bounded and eligible enter the totals.")
            if not usable.empty:
                st.write("Extract the folder into iMPACT-Start/results. In notebook 10, choose the matching "
                         "orchard and the exported annual table.")
            if st.checkbox("Prepare CSV files", key=f"s6_download_{model}_{label}"):
                name, data = export(model, source, step, events, years, monthly_record())
                st.download_button("Download rainfall tables", data, file_name=name, mime="application/zip")
    with st.expander("What if I only have monthly rainfall?"):
        monthly_lab()
    finish("Start 6", "pages/07_S7_Soil_Erodibility.py", "Next · Start 7 · Find soils that wash away easily")


def main():
    first, second, third, fourth = lesson_header(
        "Start 6", "Compare the force of two storms",
        "A rain gauge reports 24 mm today. Was it steady rain or a sudden downpour? "
        "Discover what a daily total hides about the power of rain to detach soil.",
        "Rainfall erosivity · Montefrío and Córdoba", ["Read", "Build", "Test", "Decide"], "🌧️")
    with first:
        read()
    with second:
        build()
    with third:
        record = test()
    with fourth:
        decide(record)


if __name__ == "__main__":
    main()
