"""Question-led entry to the 31 interactive iMPACT lessons."""
from __future__ import annotations

import streamlit as st

from home_experiment import sediment_budget, valley_svg
from ui import apply_theme

st.set_page_config(
    page_title="iMPACT-erosion · Find a lesson",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)
apply_theme()

# Each topic has a short public label and searchable technical terms.
LESSONS = {
    "Start": [
        ("01_S1_Climate_Gaps", "Fill gaps in a weather record", "climate data missing rainfall"),
        ("02_S2_Fill_Sinks", "Find hollows where water collects", "fill sinks terrain DEM"),
        ("03_S3_Flow_Accumulation", "Trace water downhill", "flow accumulation D8 routing runoff"),
        ("04_S4_Catchment_Delineation", "Draw a catchment around a stream", "delineation watershed outlet"),
        ("05_S5_Tillage_Erosion", "See how ploughing moves soil", "tillage erosion farming"),
        ("06_S6_Rainfall_Erosivity", "Compare the force of two storms", "rainfall erosivity R"),
        ("07_S7_Soil_Erodibility", "Find soils that wash away easily", "soil erodibility texture K"),
        ("08_S8_Topographic_Factor", "Change the length and steepness of a slope", "topographic factor LS"),
        ("09_S9_Cover_and_Practices", "Protect soil with plants and farming practices", "cover management C P"),
        ("10_S10_RUSLE_Modelling", "Map where soil loss is greatest", "RUSLE modelling erosion risk"),
        ("11_S11_Sediment_Yield", "Follow soil from a slope to a stream", "sediment yield FRN deposition"),
    ],
    "Test": [
        ("12_T1_Soil_Sampling", "Choose where to collect soil samples", "sampling design"),
        ("13_T2_Spatial_Interpolation", "Fill in a map between samples", "spatial interpolation kriging IDW"),
        ("14_T3_Interpolation_Uncertainty", "Find the least certain parts of a map", "interpolation uncertainty"),
        ("15_T4_Observed_Erosion", "Read signs of soil loss and gain", "observed erosion deposition FRN"),
        ("16_T5_Erosion_History", "Reconstruct past erosion", "history historical"),
        ("17_T6_Model_Performance", "Catch a misleading model score", "model performance correlation RMSE bias"),
        ("18_T7_Monte_Carlo", "Try thousands of possible outcomes", "Monte Carlo uncertainty simulations"),
        ("19_T8_Global_Sensitivity", "Find the input that matters most", "global sensitivity SAFE PAWN"),
        ("20_T9_Calibration", "Fit a model to field observations", "calibration equifinality"),
        ("21_T10_Validation", "Test predictions at new locations", "spatial validation predictive uncertainty"),
    ],
    "Explore": [
        ("22_E1_Synthetic_Catchment", "Shape a valley and move its outlet", "synthetic catchment terrain"),
        ("23_E2_Scenario_Baseline", "Choose a starting point for comparisons", "scenario baseline"),
        ("24_E3_Storm_Intensity", "Make a storm more intense", "rainfall intensity climate"),
        ("25_E4_Bias_Correction", "Correct errors in rainfall estimates", "bias correction"),
        ("26_E5_Climate_Loss", "Move the rainy season", "climate soil loss"),
        ("27_E6_Land_Transitions", "Change how land is used", "land use cover transitions"),
        ("28_E7_Combined_Impacts", "Change climate and land use together", "combined impacts"),
        ("29_E8_Mitigation", "Spend a limited conservation budget", "mitigation cost cover strips"),
        ("30_E9_Seasonal_Sensitivity", "Decide what to measure each season", "seasonal sensitivity SAFE PAWN"),
        ("31_E10_Robust_Decisions", "Choose a plan for an uncertain future", "robust decisions regret budget"),
    ],
}

# Routes can cross module boundaries. All links share the catalogue above.
ROUTES = [
    ("Discover", "See how soil moves.", [
        ("Why does soil wash away?", ["Start 6", "Start 7", "Start 8", "Start 9", "Start 10"]),
        ("Where does the soil end up?", ["Start 5", "Start 11", "Test 4"]),
    ]),
    ("Explore", "Try a different future.", [
        ("What if storms get stronger?", ["Explore 2", "Explore 3", "Explore 4", "Explore 5"]),
        ("How can I protect a farm?", ["Explore 6", "Explore 7", "Explore 8", "Explore 9", "Explore 10"]),
    ]),
    ("Investigate", "Check the evidence.", [
        ("Where should I take samples?", ["Test 1", "Test 2", "Test 3"]),
        ("Can I trust a prediction?", ["Test 6", "Test 7", "Test 8", "Test 9", "Test 10"]),
    ]),
]
catalogue = {
    f"{module} {i}": (f"pages/{file}.py", label, terms)
    for module, lessons in LESSONS.items()
    for i, (file, label, terms) in enumerate(lessons, start=1)
}


def link(key: str) -> None:
    path, label, _ = catalogue[key]
    st.page_link(path, label=f"**{key}** · {label}")


def matches_query(key: str, words: list[str]) -> bool:
    _, label, terms = catalogue[key]
    text = f"{key} {label} {terms}".casefold()
    return all(word in (text.split() if word.isdigit() else text) for word in words)


# Leave room for Streamlit's fixed toolbar above the first line of content.
st.markdown("&nbsp;")
st.markdown("**:green[iMPACT-erosion]**　 /　 Soil erosion lab　 ·　 Beta")
story, picture = st.columns([1, 1.15], gap="medium", vertical_alignment="center")
with story:
    st.title("Where does the soil go?", anchor=False)
    st.write(
        "Rain moves **100 tonnes of soil** in an olive grove. "
        "40 settle on the slope. The other 60 reach a stream. "
        "How much will leave the valley?"
    )
    retention = st.slider("Share of those 60 tonnes that settles in the streambed",
                          0, 100, 25, 5, format="%d%%")
    _, stored, exported = sediment_budget(retention)
    st.markdown(f"**{exported} tonnes leave the valley.** The streambed holds {stored}.")
    if st.button("Follow the soil downstream", type="primary"):
        st.switch_page(catalogue["Start 11"][0])
with picture:
    st.image(valley_svg(retention), use_container_width=True)

st.header("What would you like to find out?", anchor=False)
st.write("Pick a question to see a suggested route. Open any lesson and try changing one thing at a time.")
for column, (level, hint, questions) in zip(st.columns(3), ROUTES):
    with column:
        st.subheader(level, anchor=False)
        st.caption(hint)
        for question, sequence in questions:
            with st.expander(question):
                for key in sequence:
                    link(key)

st.divider()
st.header(f"All {len(catalogue)} lessons", anchor=False)
st.caption("Each lesson opens with an example. Look in the side panel for controls and try the quick check at the end.")
query = st.text_input("Find a lesson", placeholder="Try rain, sampling, RUSLE or Test 6").casefold().split()
if query:
    matches = [key for key in catalogue if matches_query(key, query)]
    if not matches:
        st.info("No lessons found. Try a shorter word or clear the search to see all lessons.")
    for key in matches:
        link(key)
else:
    for tab, module in zip(st.tabs([f"iMPACT-{name}" for name in LESSONS]), LESSONS):
        with tab:
            for key in catalogue:
                if key.startswith(module + " "):
                    link(key)

st.divider()
st.caption("Funded by the European Research Executive Agency (REA), HORIZON-MSCA-2021-PF-01 grant 101062258.")
