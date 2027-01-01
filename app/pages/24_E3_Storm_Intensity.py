"""Explore 3 · Follow the same water from one storm to a catchment."""
import numpy as np
import streamlit as st

import storm_experiment as lab
from lesson_ui import finish, lesson_header, predict
from ui import ROOT


def compare(p, q, peak, key):
    padding = max(0, 3 - len(p))
    fig = lab.bars(np.arange(len(p) + padding), np.pad(p, (0, padding)),
                   np.pad(q, (0, padding)), "mm", "10-minute interval from storm start",
                   peak=peak)
    fig.update_xaxes(tickformat="d", **({"dtick": 1} if len(p) < 10 else {}))
    st.plotly_chart(fig, key=key)
    a, b = [lab.rs.storm(v, 10) for v in (p, q)]
    st.write(f"**Total rain** {a['mm']:.2f} → {b['mm']:.2f} mm · "
             f"**Peak half-hour rate (I₃₀)** {a['I30']:.2f} → {b['I30']:.2f} mm/h")
    st.write(f"**Energy** {a['energy']:.2f} → {b['energy']:.2f} MJ/ha · "
             f"**Contribution to erosivity (EI₃₀)** {a['EI30']:.2f} → {b['EI30']:.2f}")
    st.caption("Shading marks the original peak half hour. Each pair of bars covers the same ten minutes.")


@st.fragment
def read():
    st.subheader("One hour, two ways to deliver 18 mm")
    st.write("Imagine rain falling evenly for an hour. Move some of the second half’s rain "
             "into the first half. What will happen to the force of the storm?")
    predict("Which measurement must stay the same?",
            {"Total rain": "", "Peak intensity": "Count the water in the first three bars.",
             "Erosivity": "Faster rain can deliver more energy per millimetre."},
            "Total rain", "Exactly. Every millimetre added early comes out of the second half.", "e3_guess")
    amount = st.slider("Move this share of the second half’s rain (%)", 0, 60, 25, 5)
    p = np.full(6, 3.)
    compare(p, lab.bias.redistribute(p, 0, amount, 0, 0), 0, "example")
    st.info("Rainfall energy × peak half-hour rate → storm erosivity → annual sum. "
            "Average the annual sums to estimate the rainfall factor R used in RUSLE.")
    st.caption("This invented example stays here. Open Shift to experiment with Montefrío.")


def reset():
    st.session_state.e3_w = st.session_state.e3_b = 0


def shift():
    st.subheader("Can you intensify a storm without adding rain?")
    st.write("Start with **Between at 0%**. Try **Within at 0%, 25% and 50%** on the first "
             "three storms. Which storm barely responds? Which starts counting towards R?")
    st.session_state.setdefault("e3_w", 25)
    left, right = st.columns(2)
    w = left.slider("Within · concentrate rain in the peak (%)", 0, 60, step=5, key="e3_w")
    b = right.slider("Between · move rain to the largest storm (%)", 0, 60, step=5, key="e3_b")
    st.button("Restore original rainfall", on_click=reset)
    st.caption("First, each smaller storm gives a share to the rainiest storm in its month. "
               "Then each storm shifts a share of the rain outside its peak into that half hour. "
               "Storms crossing a month boundary stay unchanged.")
    _, events, depths = lab.inputs()
    run = lab.simulate(w, b)
    examples = ["2020-03-04 09:50", "2023-12-22 03:20", "2024-03-24 07:40"]
    first = [i for date in examples for i in events.index[events.start == date]]
    order = first + events.drop(first).sort_values("EI30", ascending=False).index.tolist()
    labels = {i: f"{r.start:%Y-%m-%d %H:%M} · {r.mm:.2f} mm" for i, r in events.iterrows()}
    i = st.selectbox("Inspect a storm by start time and original depth", order, format_func=labels.get)
    row = run.table.loc[i]
    compare(depths[i], run.series[i], int(events.loc[i, "peak_start"]), "record")
    status = {True: "counts", False: "excluded"}
    st.write(f"**In the annual sum** · {status[row.eligible]} → {status[row.eligible_new]}")
    if row.month != row["last"].to_period("M"):
        st.info("This storm spans two months. Both controls leave it untouched.")
    elif np.isclose(row.I30 * .5, row.mm):
        st.info("All the rain already fits inside half an hour. Only a transfer between storms can change its total.")
    with st.expander("Which storms count?"):
        st.write("Six dry hours separate storms. A storm counts if it delivers at least "
                 "12.7 mm in total or 6.35 mm in 15 minutes. We assume a steady rate inside "
                 "each ten-minute interval. Excluded storms still contribute to monthly rainfall.")
    return run


def test(run):
    st.subheader("Raise mean erosivity by 25% while keeping every monthly total")
    a = run.annual
    m = run.monthly
    t = run.table
    st.write(f"**Within {run.within}% · Between {run.between}%** · {len(t)} storms. "
             "Return to Shift to try another combination.")
    change = run.factor - 1
    (st.success if change >= .25 else st.info)(
        f"Mean R changed by **{change:+.1%}**. "
        + ("Target reached. Can you do it with just one control?" if change >= .25 else
           "Try Between at 15%. Which storm receives the extra rain?"))
    st.plotly_chart(lab.bars(a.index, a.R, a.R_new, "MJ mm ha⁻¹ h⁻¹ yr⁻¹", "Year"))
    year = a.delta_R.abs().idxmax()
    st.write(f"**Mean R** {a.R.mean():,.1f} → {a.R_new.mean():,.1f}. "
             f"The largest absolute change occurred in **{year}** ({a.loc[year, 'delta_R']:+,.1f})."
             if abs(change) > 1e-10 else f"**Mean R** {a.R.mean():,.1f} in both series.")
    st.write(f"**{sum(~t.eligible & t.eligible_new)}** storms now count and "
             f"**{sum(t.eligible & ~t.eligible_new)}** stopped counting.")
    st.subheader("What would a monthly rain gauge miss?")
    st.write(f"Across **{len(m)} months**, the largest difference in rainfall is "
             f"**{(m.mm_new-m.mm).abs().max():.8f} mm**. The mean Modified Fournier Index "
             f"stays at **{a.MFI.mean():.2f} mm**. It uses only monthly totals, so it cannot "
             "detect changes inside each month.")
    with st.expander("Check the rain balance and find the biggest contributors"):
        st.caption("MFI is the sum of squared monthly depths divided by annual rainfall. "
                   "Columns ending in _new show the scenario.")
        st.dataframe(a.round(3))
        st.dataframe(m.set_axis(m.index.astype(str)).round(5))
        st.write("Five storms ranked by absolute change in EI₃₀")
        st.dataframe(t.loc[t.delta.abs().nlargest(5).index,
                           ["start", "mm", "mm_new", "EI30", "EI30_new", "delta"]].round(2),
                     hide_index=True)


@st.cache_data(show_spinner=False)
def baseline(path):
    return lab.rs.baseline(ROOT, path)


def decide(run):
    st.subheader("Would you revise your soil loss estimate?")
    saved = st.session_state.get("e2_montefrio")
    session = "Explore 2 · last Montefrío reference in this session"
    options = {session: None} if saved else {}
    options["Supplied Montefrío reference"] = None
    for folder in sorted((ROOT / "iMPACT-Explore" / "results").glob("Montefrio_Baseline_*")):
        if (folder / "summary.csv").is_file():
            options[folder.name] = folder
    choice = st.selectbox("Full modelled area in Montefrío", list(options))
    try:
        base = saved if choice == session else baseline(options[choice])
    except (ValueError, KeyError, OSError) as exc:
        st.error(f"Choose another baseline. {exc}")
        return
    settings = lab.record(run, base)
    st.caption(f"{base['source']} · {base['area_ha']:.2f} ha")
    st.write(f"Within **{run.within}%** and Between **{run.between}%** give a storm-based "
             f"R multiplier of **{run.factor:.3f}**. Apply that relative change to the "
             f"baseline R ({base['R']:,.1f} → {settings['applied_R']:,.1f}) and hold soil, "
             "terrain, cover and practices fixed.")
    left, right = st.columns(2)
    left.metric("Baseline gross loss", f"{base['baseline_t_yr']:,.1f} t/yr")
    right.metric("Scenario gross loss", f"{settings['scenario_t_yr']:,.1f} t/yr",
                 f"{run.factor - 1:+.1%}", delta_color="inverse")
    st.info("These estimates cover sheet and rill erosion. Sediment reaching the outlet "
            "also depends on transport and deposition. This experiment assigns no probability "
            "to future storms.")
    st.write("Would you request ten-minute data before choosing a conservation measure? "
             "Use one storm and the monthly balance to justify your decision.")
    if st.button("Freeze this scenario for Explore 4", type="primary"):
        with st.spinner("Packing the paired rainfall series…"):
            st.session_state["e3_rain"] = dict(within=run.within, between=run.between,
                                               pair=run.pair.copy(), settings=settings,
                                               archive=lab.archive(run, settings))
    frozen = st.session_state.get("e3_rain")
    if frozen:
        st.success(f"Saved in this session · Within {frozen['within']}% · Between {frozen['between']}% "
                   f"· {frozen['settings']['source']}")
        if frozen["settings"] != settings:
            st.warning("Your current experiment differs from the saved one. Freeze again to replace it.")
        st.download_button("Download saved rainfall and results", frozen["archive"],
                           "Montefrio_Rain_streamlit.zip", "application/zip")
    finish("Explore 3", "pages/25_E4_Bias_Correction.py", "Next · Explore 4 · Bias correction of rainfall scenarios")


def main():
    one, two, three, four = lesson_header(
        "Explore 3", "Rainfall scenarios and storm intensity",
        "Can the same monthly rain cause more erosion?",
        "Montefrío · 2020–2024", ["Read", "Shift", "Test", "Decide"], "⛈️")
    with one:
        read()
    with two:
        run = shift()
    with three:
        test(run)
    with four:
        decide(run)


main()
