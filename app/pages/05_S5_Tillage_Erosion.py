"""Start 5 · Explore soil redistribution by tillage."""
import numpy as np
import streamlit as st

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from tillage_experiment import (Practice, REFERENCE, orchard, package, simulate,
                                slope_picture, rate_map, transect)


@st.cache_data(max_entries=2, show_spinner="Reading the orchard terrain…")
def load(site):
    dem, grid, dx = orchard(ROOT / "Case_studies" / site)
    return dem, grid, dx, simulate(dem, dx, REFERENCE)


@st.fragment
def read():
    st.subheader("Follow soil through the middle patch", anchor=False)
    st.write("A plough moves soil downhill through three patches, 5 m apart. "
             "The dashed line shows a straight slope. Raise the middle patch to make a shoulder, "
             "then lower it to make a hollow.")
    picture, controls = st.columns([1.2, 1], gap="medium")
    with controls:
        middle = st.slider("Middle elevation (m)", 99.2, 100.8, 100., .1)
        passes = st.slider("Passes in this example", 0, 5, 2)
        k = Practice(passes=passes).k
        incoming, outgoing = k * (101-middle), k * (middle-99)
        net = outgoing - incoming
        if not passes:
            st.info("The plough stays parked. No soil moves between patches.")
        elif np.isclose(net, 0):
            st.info("Soil moves through the patch. Equal amounts enter and leave, so its mass stays the same.")
        else:
            verb = "loses" if net > 0 else "gains"
            st.write(f"The middle patch **{verb} {abs(net)*1000:.0f} kg per year**. "
                     f"More soil {'leaves than enters' if net > 0 else 'enters than leaves'}.")
    with picture:
        st.image(slope_picture(middle, incoming, outgoing), width="stretch",
                 alt=f"Middle elevation {middle:.1f} m. In {incoming:.3f}, out {outgoing:.3f} tonnes per year.")
        st.caption("An enlarged side view. Changing this example leaves the orchard settings untouched.")
    predict("With two passes, what happens if the middle patch rises from 100 to 100.4 m?",
            {"It gains soil": "Look at the steeper drop to the right. Which way does more soil move?",
             "It loses soil": "", "Its mass stays the same": "Compare the two arrows at 100.4 m."},
            "It loses soil", "The slope steepens downhill. More soil leaves the patch than reaches it.",
            "s5_prediction")
    st.caption("Next · In Plough, try to halve the amount removed across an orchard.")


def reset():
    for key, value in dict(depth=15, passes=2, direction="Both axes", density=1.5, travel=1.).items():
        st.session_state["s5_" + key] = value


def plough():
    st.subheader("Can you halve soil removal and still plough?", anchor=False)
    if "s5_depth" not in st.session_state:
        reset()
    sites = list_sites()
    site = st.selectbox("Orchard", sites, format_func=lambda s: {"Montefrio": "Montefrío",
                        "SantaCruz": "Santa Cruz"}.get(s, s))
    dem, grid, dx, reference = load(site)
    st.write("Start with **15 cm and two passes a year**. Try changing just one setting. "
             "The reference uses both grid directions, a soil density of 1.5 t/m³ and a travel factor of 1 m.")
    left, right = st.columns(2)
    depth = left.slider("Working depth (cm)", 5, 35, key="s5_depth")
    passes = right.slider("Passes per year", 0, 5, key="s5_passes")
    direction = st.radio("Allow soil to move along", ["Both axes", "East-west", "North-south"],
                         horizontal=True, key="s5_direction")
    with st.expander("How far does the plough move soil?"):
        st.write("The travel factor scales movement with slope. At a 10% slope, a factor of 1 m "
                 "gives 10 cm of net downslope travel per pass. The direction setting limits which "
                 "neighbours exchange soil. Both axes uses the same coefficient along each axis.")
        travel = st.slider("Travel factor (m per pass)", .1, 2., step=.1, key="s5_travel")
        density = st.slider("Soil bulk density (t/m³)", 1., 1.8, step=.05, key="s5_density")
    st.button("Restore reference settings", on_click=reset)
    practice = Practice(depth / 100, density, travel, passes, direction)
    trial = simulate(dem, dx, practice)
    reduction = 100 * (1 - trial[1] / reference[1])
    a, b = st.columns(2)
    a.metric("Reference removal", f"{reference[1]:,.1f} t/yr")
    b.metric("Your removal", f"{trial[1]:,.1f} t/yr", f"{-reduction:+.1f}% vs reference" if abs(reduction)>1e-8 else "Same total", delta_color="inverse")
    if not passes:
        st.info("No tillage gives zero removal. Keep at least one pass for the challenge.")
    elif direction != REFERENCE.direction or not np.isclose(density, REFERENCE.density):
        st.info("For a fair challenge, restore both axes and a density of 1.5 t/m³.")
    elif reduction >= 50 - 1e-8:
        st.success("Target reached. Can you get the same result with a different depth and number of passes?")
    else:
        st.write(f"**Target ≤ {reference[1]/2:,.2f} t/yr.** Try fewer passes or a shallower cut.")
    st.subheader("Where does the soil go?", anchor=False)
    widths = np.isfinite(dem).sum(axis=1)
    rows = np.flatnonzero(widths >= 2).tolist()
    row = st.select_slider("Move the dashed line from north to south", rows,
                           value=int(widths.argmax()), key=f"s5_row_{site}")
    limit = float(np.nanpercentile(abs(reference[0]), 98))
    st.caption("Red (+) loses soil. Blue (−) gains soil. Both maps use the same scale in t/ha/yr. "
               "The strongest colours include all values beyond the reference’s 98th percentile of absolute change.")
    for col, label, rates in zip(st.columns(2), ("Reference", "Your scenario"), (reference[0], trial[0])):
        col.markdown(f"**{label}**")
        col.plotly_chart(rate_map(rates, row, limit), key="s5_map_"+label, theme=None,
                         alt=f"{label} net soil loss in {site}, with a cross-section at row {row}.",
                         config={"displayModeBar": False})
    st.markdown(f"**Row {row} · West to east**")
    st.write("Match the land profile above to the bars below. Bars above zero show loss. "
             "The dotted line shows the reference. Blank stretches fall outside the field.")
    st.plotly_chart(transect(dem, reference[0], trial[0], row, dx), theme=None,
                    alt="Elevation and net soil loss along the selected row.")
    values = trial[0][row]
    st.caption(f"On this line, {sum(values > 1e-8)} cells lose soil and {sum(values < -1e-8)} gain it. "
               "With both axes enabled, soil can also enter or leave this line from the north or south.")
    return site, grid, practice, reference, trial


def test(site, practice, trial):
    st.subheader("Does any soil cross the field edge?", anchor=False)
    st.write(f"**{site} · {practice.passes} passes per year · {practice.direction}.** "
             "Every transfer takes soil from one cell and gives it to a neighbour. "
             "The model blocks transfer at the edge and across missing cells.")
    _, removed, deposited = trial
    a, b = st.columns(2)
    a.metric("Lost by eroding cells", f"{removed:,.2f} t/yr")
    b.metric("Gained by receiving cells", f"{deposited:,.2f} t/yr")
    if np.isclose(removed, deposited):
        st.success("The two totals balance. The field exports 0 t/yr by construction.")
    else:
        st.error("The budget does not balance. Check the calculation before using this run.")
    st.write("A balanced field can still lose topsoil on its ridges. Water could carry soil out of "
             "the orchard, and a real plough could cross this boundary.")
    st.subheader("Test the model on a tiny field", anchor=False)
    shape = st.radio("Choose three elevations, 5 m apart", ["Flat", "Ridge", "Hollow"], horizontal=True, index=1)
    middle = {"Flat": 100., "Ridge": 101., "Hollow": 99.}[shape]
    st.caption("This separate test always uses the reference practice. Try a flat field, then reverse the slope.")
    rates = simulate(np.array([[100., middle, 100.]]), 5., REFERENCE)[0][0]
    for col, label, z, value in zip(st.columns(3), ["West", "Centre", "East"], [100, middle, 100], rates):
        kg = value * (5**2 / 10000) * 1000
        col.metric(f"{label} · {z:g} m", "0 kg/yr" if kg == 0 else f"{kg:+.0f} kg/yr")
    st.write("Positive means loss and negative means gain. " + {
        "Flat": "With no height difference there is no transfer.",
        "Ridge": "The centre loses 450 kg to each neighbour.",
        "Hollow": "Each neighbour sends 450 kg into the centre."}[shape])
    st.caption("These checks test the calculation. Field measurements would be needed to test the predicted rates.")


def decide(site, grid, practice, reference, trial):
    st.subheader("What would you recommend to the grower?", anchor=False)
    st.write(f"**{site} · {practice.depth*100:.0f} cm · {practice.passes} passes per year · {practice.direction}.** "
             f"Your plan removes **{trial[1]:,.2f} t/yr** from eroding cells, compared with "
             f"**{reference[1]:,.2f} t/yr** under the reference practice.")
    st.write("Find a second plan that protects the ridges. Consider fuel use and whether the grower "
             "can still control weeds. The model cannot tell you the yield or cost of either plan.")
    with st.expander("Why can different plans give the same map?"):
        st.write("Working depth × bulk density × travel factor × passes per year gives the transport "
                 f"coefficient **{practice.k:.3f} t/m/yr**. With the same terrain and directions, "
                 "equal coefficients give identical maps. Compare one pass at 20 cm with two at 10 cm.")
    with st.expander("Save maps for the Start 11 notebook"):
        st.write("Extract the ZIP into iMPACT-Start/results. In notebook 11, choose the same orchard "
                 "and select the scenario to combine signed tillage and water redistribution. "
                 "Move an earlier export aside before extracting another for the same orchard.")
        if st.checkbox("Prepare the download", key=f"s5_export_{site}_{practice}"):
            st.download_button("Download maps and settings", package(site, grid, practice, reference, trial),
                               file_name=f"{site}_Tillage_Streamlit.zip", mime="application/zip")
    finish("Start 5", "pages/06_S6_Rainfall_Erosivity.py", "Next · Start 6 · Compare the force of two storms")


def main():
    first, second, third, fourth = lesson_header(
        "Start 5", "See how ploughing moves soil",
        "Can a ridge lose topsoil while the orchard keeps every tonne? Follow the soil from one patch to the next.",
        "Tillage erosion · Montefrío and Santa Cruz", ["Read", "Plough", "Test", "Decide"], "🚜")
    with first:
        read()
    with second:
        run = plough()
        site, _, practice, _, trial = run
        st.session_state[f"tillage_map_{site}"] = (trial[0], practice)
        st.session_state["routing_site"] = site
        st.caption("Start 11 can now use this tillage map for the same orchard in this session.")
        st.page_link("pages/11_S11_Sediment_Yield.py", label="Use this practice in Start 11")
    with third:
        test(run[0], run[2], run[4])
    with fourth:
        decide(*run)


if __name__ == "__main__":
    main()
