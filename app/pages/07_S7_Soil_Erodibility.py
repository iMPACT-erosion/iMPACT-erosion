"""Start 7 · Explore soil erodibility without changing the field data."""
import streamlit as st
import lesson_factors as exchange
import pandas as pd
import plotly.graph_objects as go

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from iMPACTools.erodibility import STRUCTURE, PERMEABILITY, UNIT, read_samples
from erodibility_experiment import (terms, estimate, priorities, texture_picture,
                                    point_map, ranking_plot, export)

PLOT_OPTIONS = {"displayModeBar": False}
PLOT_MULTIPLIER = 700 * 2 * .15 * 1  # R × LS × C × P


@st.cache_data(max_entries=2, show_spinner="Checking the soil samples…")
def load(site):
    return read_samples(ROOT / "Case_studies" / site)


def read():
    st.subheader("What changes when sand gives way to silt?", anchor=False)
    st.write("Imagine two plots under the same storm, with the same slope, crop and management. "
             "Both soils contain 20% clay and 2% organic matter. Only the balance of sand and silt changes.")
    for col, letter, silt in zip(st.columns(2), "AB", (20, 40)):
        col.markdown(f"**Soil {letter}**")
        col.image(texture_picture(80-silt, silt, 20, 0), width="stretch",
                  alt=f"Soil {letter}. {80-silt}% sand, {silt}% silt and 20% clay.")
    st.caption("Read the strip from left to right as sand, silt and clay. We assume no very fine sand in either sample.")
    result = predict("Which plot does the nomograph predict will lose more soil?",
                     {"Soil A": "Try replacing sand with silt in Mix. Watch how the texture term changes.",
                      "Soil B": "", "Equal loss": "The rain is identical, but the soils can respond differently."},
                     "Soil B", "More silt raises K in this comparison. With all other factors fixed, "
                     "a higher K means greater predicted sheet and rill erosion.", "s7_prediction")
    if result:
        a, b = [sum(terms(s, 20, 0, 2, 3, 4)) for s in (20, 40)]
        st.write(f"Soil A has K = **{a:.4f}** and soil B has K = **{b:.4f}**. "
                 f"The same RUSLE plot would lose **{b/a:.2f} times** as much soil with B.")
    st.caption(f"K is soil erodibility, expressed here in {UNIT}. The nomograph estimates it from soil properties.")
    st.write("Next · In Mix, start from soil B and try to bring its predicted loss down by 20%.")


def reset_mix():
    for name, value in dict(silt=40, clay=20, fine=0, om=2., structure=3, permeability=4).items():
        st.session_state["s7_"+name] = value


@st.fragment
def mix():
    st.subheader("Can you lower predicted loss by 20%?", anchor=False)
    st.write("Change one property at a time. First try increasing organic matter alone. "
             "Then restore soil B and replace some silt with sand. These are hypothetical soils.")
    if "s7_silt" not in st.session_state:
        reset_mix()
    left, right = st.columns(2)
    silt = left.slider("Silt (%)", 0, 70, key="s7_silt")
    clay = right.slider("Clay (%)", 0, 100, key="s7_clay")
    share = left.slider("Very fine share of sand (%)", 0, 100, step=5, key="s7_fine")
    om = right.slider("Organic matter (%)", 0., 4., step=.1, key="s7_om")
    with st.expander("Change how soil clumps and how easily water passes through"):
        structure = st.selectbox("Soil structure", list(range(1,5)), key="s7_structure",
                                 format_func=lambda i: STRUCTURE[i-1])
        perm = st.selectbox("Permeability", list(range(1,7)), key="s7_permeability",
                            format_func=lambda i: PERMEABILITY[i-1])
    st.button("Restore soil B", on_click=reset_mix)
    sand = 100-silt-clay
    fine = sand*share/100
    if sand < 0:
        st.warning(f"Silt and clay already add up to {silt+clay}%. Reduce either by at least {-sand} points.")
        return
    fig, result = st.columns(2)
    fig.image(texture_picture(sand, silt, clay, fine), width="stretch",
              alt=f"{sand}% sand, including {fine:g}% of the whole soil as very fine sand.")
    fig.write(f"Very fine sand is **{share}% of the sand**. That is **{fine:g}% of the whole soil**.")
    if silt + fine > 70:
        result.warning("Silt plus very fine sand exceeds the 70% limit. Reduce one of them.")
        return
    parts = terms(silt, clay, fine, om, structure, perm)
    k = sum(parts)
    base = sum(terms(40, 20, 0, 2, 3, 4))
    if k <= 0:
        result.warning("This combination gives a non-positive K. Try another structure, permeability or texture.")
        return
    change = 100 * (k/base-1)
    result.metric("Your K", f"{k:.4f}", f"{change:+.1f}% vs soil B", delta_color="off")
    result.write(f"Annual soil loss goes from **{base*PLOT_MULTIPLIER:.2f}** to **{k*PLOT_MULTIPLIER:.2f} t/ha**.")
    st.caption("Illustrative RUSLE plot with R = 700, LS = 2, C = 0.15 and P = 1. "
               "Texture is a site property. Farmers cannot readily change it.")
    if change <= -20 + 1e-8:
        st.success("Target reached. Can you do it again while keeping the original texture?")
    else:
        st.info("Aim for a K of {:.4f} or less. Watch which term changes below.".format(base*.8))
    st.markdown("**What adds to K or subtracts from it?**")
    chart = go.Figure()
    for title, values, colour in [("Soil B", terms(40,20,0,2,3,4), "#9daeb7"),
                                  ("Your soil", parts, "#239588")]:
        chart.add_bar(x=values, y=["Texture + organic matter", "Structure", "Permeability"],
                      orientation="h", name=title, marker_color=colour,
                      hovertemplate="%{x:+.5f}<extra>"+title+"</extra>")
    chart.update_yaxes(autorange="reversed", tickvals=["Texture + organic matter","Structure","Permeability"],
                       ticktext=["Texture<br>+ organics","Structure","Permeability"])
    chart.update_layout(height=275, margin=dict(t=48,l=92,r=18,b=40),
                        legend=dict(orientation="h",y=1.02,yanchor="bottom"))
    st.plotly_chart(chart, theme=None, config=PLOT_OPTIONS, alt="Contributions to K for soil B and your soil.")
    st.caption(f"Your K combines texture and organic matter ({parts[0]:+.5f}), "
               f"structure ({parts[1]:+.5f}) and permeability ({parts[2]:+.5f}). "
               "The samples in Test are independent of these settings.")


def pick_point(key, a, b, target, valid):
    points = st.session_state[key].selection.points
    if not points:
        return
    code = points[-1].get("customdata")
    if isinstance(code, list):
        code = code[0]
    if code not in valid:
        st.session_state["s7_notice"] = "This sample is incomplete. See the data checks below."
        return
    other = b if target == a else a
    if code == st.session_state[other]:
        st.session_state[other] = st.session_state[target]
    st.session_state[target] = code
    st.session_state["s7_notice"] = ""


def compare(field, audit, site):
    a, b = f"s7_a_{site}", f"s7_b_{site}"
    ids = field.ID.tolist()
    if a not in st.session_state:
        st.session_state[a], st.session_state[b] = field.nlargest(1,"K").ID.iloc[0], field.nsmallest(1,"K").ID.iloc[0]
    target = st.radio("A click on the map sets", ["Sample A", "Sample B"], horizontal=True)
    key = f"s7_map_{site}"
    st.plotly_chart(point_map(field, audit, pair=(st.session_state[a],st.session_state[b])),
                    key=key, theme=None, config=PLOT_OPTIONS, selection_mode="points", on_select=lambda: pick_point(
                        key, a, b, a if target == "Sample A" else b, ids),
                    alt=f"Sample positions in {site}. Use the two lists below to select any complete sample.")
    if st.session_state.get("s7_notice"):
        st.info(st.session_state.pop("s7_notice"))
    left, right = st.columns(2)
    one = left.selectbox("Sample A", ids, key=a)
    two = right.selectbox("Sample B", ids, key=b)
    if one == two:
        st.info("Choose two different samples to compare.")
        return
    pair = field.set_index("ID").loc[[one, two]]
    x, y = pair.iloc[0], pair.iloc[1]
    left.metric("Nomograph K · A", f"{x.K:.5f}")
    right.metric("Nomograph K · B", f"{y.K:.5f}")
    diff = x.K-y.K
    st.write(f"On the same example plot, A minus B gives **{PLOT_MULTIPLIER*diff:+.2f} t/ha/yr**. "
             "These are model estimates at sample locations.")
    rows = {"Sand (%)":"sand", "Silt (%)":"silt", "Clay (%)":"clay", "Organic carbon (%)":"OC",
            "Organic matter used (%)":"OM", "Very fine sand (%)":"VFS",
            "Texture + organic matter":"texture_OM", "Structure term":"structure",
            "Permeability term":"permeability", "Nomograph K":"K", "EPIC K":"K_EPIC"}
    st.dataframe(pair[list(rows.values())].rename(columns={v:k for k,v in rows.items()}).T.round(5))
    delta = (x[["texture_OM","structure","permeability"]] - y[["texture_OM","structure","permeability"]]).astype(float)
    if delta.abs().max() > 1e-10:
        biggest = delta.abs().idxmax()
        label = "texture and organic matter" if biggest == "texture_OM" else biggest
        st.write(f"The largest difference comes from **{label}** ({delta[biggest]:+.5f} in A minus B).")
    else:
        st.write("The two samples have the same three nomograph terms.")


def test():
    st.subheader("Compare two places in the orchard", anchor=False)
    site = st.selectbox("Orchard", list_sites("soil/soil_texture.xls"),
                        format_func=lambda s: {"Montefrio":"Montefrío","SantaCruz":"Santa Cruz"}.get(s,s))
    audit, samples = load(site)
    st.write(f"**{len(samples)} of {len(audit)} samples** pass the checks. "
             "Start with the highest and lowest nomograph estimates. Click a point or use the lists below.")
    with st.expander("How were the soil properties estimated?"):
        share = st.slider("Assumed very fine share of sand at every site (%)", 0, 70, 0, 5)
        st.write("The sample file gives organic carbon. Multiply by 1.724 to estimate organic matter, "
                 "then cap it at 4% for the nomograph. Texture provides approximate structure and "
                 "permeability classes. EPIC uses texture and organic carbon directly.")
    field = estimate(samples, share/100)
    st.caption(f"Very fine sand assumption · {share}% of sand. "
               f"Organic matter capped at {int((field.OM_raw>4).sum())} sites. "
               "Coordinates are distances from the western and southern limits of the sample locations.")
    compare(field, audit, site)
    with st.expander("Data checks · what would you measure again?"):
        excluded = audit.loc[audit.status != "Ready"]
        if excluded.empty:
            st.write("Every sample passes the checks. Try Santa Cruz to see why some points are excluded.")
        else:
            st.write("Crosses mark excluded points. OC means organic carbon. Each row shows the first failed check.")
            st.write(" · ".join(f"{status} — {n}" for status,n in excluded.status.value_counts().items()))
        st.dataframe(audit[["ID","sand","silt","clay","texture_sum","OC","status"]], hide_index=True)
    st.caption("Next · In Decide, see whether a second equation would send you to the same places.")
    return site, field, audit


def decide(site, field, audit):
    st.subheader("You have time for five visits. Where would you go?", anchor=False)
    st.write(f"**{site}** · Each equation selects the highest K values among the same {len(field)} complete samples. "
             "Change your visit budget to see how much the lists overlap.")
    n = st.slider("Number of visits", 1, len(field), min(5,len(field)), key=f"s7_visits_{site}")
    groups = priorities(field,n)
    common = int((groups == "Both").sum())
    st.write(f"**{common} of {n} visits** appear on both lists. Switching to EPIC replaces **{n-common}**.")
    view = st.radio("Compare the choices", ["Visit map", "Equation comparison"], horizontal=True)
    if view == "Visit map":
        chart = point_map(field, audit, groups=groups)
        st.caption("Stars mark shared visits. Diamonds and squares mark visits chosen by only one equation.")
    else:
        chart = ranking_plot(field, groups)
        st.caption("Above the dotted line EPIC gives a higher K. Distance from the line shows disagreement.")
    st.plotly_chart(chart, theme=None, config=PLOT_OPTIONS,
                    alt=f"{view} for {site}. Both equations select {common} of {n} visits together.")
    for group in ("Both", "Nomograph only", "EPIC only"):
        st.write(f"**{group}** · " + (", ".join(field.loc[groups == group, "ID"].astype(str)) or "None"))
    row = field.loc[field.delta_K.abs().idxmax()]
    st.write(f"The biggest disagreement is at **{row.ID}**. Switching from the nomograph to EPIC "
             f"changes K from **{row.K:.5f} to {row.K_EPIC:.5f}**. "
             f"On the example plot that changes predicted loss by **{PLOT_MULTIPLIER*row.delta_K:+.2f} t/ha/yr**.")
    st.info("Would you revisit a shared priority or investigate a disagreement? "
            "Neither equation measures actual erosion. Slope, rain and cover can change the priority.")
    with st.expander("Save samples for Start 10"):
        st.write("Choose which K goes into the workbook. The ZIP includes all complete points, both "
                 "calculations and the original data checks. Extract it into iMPACT-Start/results "
                 "and select the same orchard and point file in notebook 10.")
        model = st.radio("Workbook equation", ["Nomograph","EPIC"], horizontal=True)
        exchange.remember(site, "soil", "K", lambda: export(site,model,field,audit))
        if st.checkbox("Prepare the download", key=f"s7_export_{site}_{model}_{field.vfs_share.iloc[0]}"):
            name, data = export(site,model,field,audit)
            st.download_button("Download samples and checks", data, file_name=name, mime="application/zip")
    finish("Start 7", "pages/08_S8_Topographic_Factor.py", "Next · Start 8 · Change the length and steepness of a slope")


def main():
    first, second, third, fourth = lesson_header(
        "Start 7", "Find soils that wash away easily",
        "The same storm hits two plots. How much difference can the soil itself make?",
        "Soil erodibility · Montefrío and Santa Cruz", ["Read", "Mix", "Test", "Decide"], "🪨")
    with first:
        read()
    with second:
        mix()
    with third:
        run = test()
    with fourth:
        decide(*run)


if __name__ == "__main__":
    main()
