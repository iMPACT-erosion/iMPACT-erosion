"""Start 10 · A field decision with RUSLE and eight alternative formulations."""
from base64 import b64decode

import numpy as np
import pandas as pd
import streamlit as st
import lesson_factors as exchange

from ui import ROOT, list_sites
from lesson_ui import finish, lesson_header, predict
from iMPACTools.rusle_viewer import _layer
from rusle_experiment import (archive, baseline, curve_chart, ensemble, equation_svg, evaluate,
                              simulate, sources, stamps)
from topography_experiment import viewer


@st.cache_data(max_entries=4, show_spinner="Aligning soil, terrain and management inputs…")
def calculate(selection, r, c, p, versions):
    with exchange.paths(selection) as resolved:
        return baseline(ROOT, resolved, r, c, p)


@st.cache_data(max_entries=3, show_spinner="Matching storms, soil samples and slopes for eight models…")
def compare(selection, r, c, p, versions):
    with exchange.paths(selection) as resolved:
        return ensemble(ROOT, calculate(selection, r, c, p, versions), resolved)


@st.fragment
def read():
    st.subheader("What can one hectare tell you?", anchor=False)
    st.write("The Revised Universal Soil Loss Equation (RUSLE) multiplies five factors. "
             "Keep rain, soil and terrain fixed. Try changing cover or working along the contour.")
    choice = st.radio("Example plot", ["Initial", "Halve C", "Halve P", "Halve both"], horizontal=True)
    c = .1 if choice in ("Halve C","Halve both") else .2
    p = .5 if choice in ("Halve P","Halve both") else 1.
    left, right = st.columns(2)
    left.image(equation_svg(c,p), width="stretch",
               alt=f"700 times 0.03 times 2 times {c} times {p} gives {42*c*p:.2f} tonnes per hectare per year.")
    left.caption("A is the estimated long-term annual loss from sheet and rill erosion. "
                 "The orange factors represent management. This example stays separate from the orchard.")
    with right:
        st.write(f"The initial estimate is **8.40 t/ha/yr**. Your choice saves **{8.4-42*c*p:.2f} t/ha/yr**.")
        predict("If you halve C on just one fifth of an orchard, what determines the total saving?",
                {"Only the area treated":"Compare an eroding slope with a nearly flat patch.",
                 "The share of initial loss on that land":"",
                 "Only the rainfall":"Rain is the same across this example orchard."},
                "The share of initial loss on that land",
                "Halving C saves half of the loss on the treated cells. To save 20% overall, "
                "they must account for at least 40% of the initial loss.", "s10_prediction")
    st.caption("Next · In Map, find out where high soil erodibility and steep or long slopes coincide.")


def inputs():
    site = st.selectbox("Orchard", list_sites("topo/LS_factor.tif"),
                        format_func=lambda s: {"Montefrio":"Montefrío","SantaCruz":"Santa Cruz"}.get(s,s))
    selection = dict(site=site, rain=None, soil=None, ls=None, cp=None)
    with st.expander("Change the inputs or reuse earlier lessons"):
        st.write("The example uses R = 700, the supplied K and LS maps, C = 0.20 and P = 1. "
                 "Use Keep in Start 6–9, then choose This session below. Local notebook exports are also available.")
        options = sources(ROOT,site)
        for key, title, default in [("rain","Start 6 · Rainfall","Manual R"),
                                    ("soil","Start 7 · Soil","Supplied K"),
                                    ("ls","Start 8 · Terrain","Supplied LS"),
                                    ("cp","Start 9 · Management","Manual C and P")]:
            options[key] = exchange.options(site, key, options[key])
            if options[key]:
                name = st.selectbox(title, [default, *options[key]], key=f"s10_{key}_{site}")
                selection[key] = options[key].get(name)
        if not any(options.values()):
            st.caption("No compatible saved runs found for this orchard. All experiments work with the example inputs.")
        r = st.number_input("Annual rainfall erosivity (R)", min_value=1., value=700., step=25.,
                            disabled=selection["rain"] is not None)
        left,right = st.columns(2)
        c = left.slider("Cover (C)", .01, 1., .20, .01, disabled=selection["cp"] is not None)
        p = right.slider("Practice (P)", .05, 1., 1., .05, disabled=selection["cp"] is not None)
    files = {k:None if isinstance(v,bytes) else v for k,v in selection.items()}
    args = selection, r, c, p, stamps(files)
    base = calculate(*args)
    run = base.run
    if selection["cp"]:
        with exchange.paths({"cp":selection["cp"]}) as resolved:
            saved = pd.read_csv(resolved["cp"]).iloc[0]
        if selection["soil"] or saved.LS_source != run.record["LS_source"] or not np.isclose(run.R,saved.R):
            st.info("The selected maps or rain differ from Start 9. Only C and P are transferred.")
    st.write(f"**{site}** · R = {run.R:,.2f} · C = {run.C:.4f} · P = {run.P:.3f}. "
             f"The maps cover **{run.maps.area:.2f} ha** of hillslopes. Channels are excluded.")
    return base, args


def inspect(base):
    maps = base.run.maps
    layers = {"Gross loss":(base.rates,"YlOrRd","t/ha/yr",2), "Soil K":(maps.K,"YlGn","K",5),
              "Terrain LS":(maps.LS,"YlOrBr","LS",2)}
    name = st.radio("Inspect a map", list(layers), horizontal=True)
    layer, palette, units, digits = layers[name]
    values = layer[maps.valid]
    low = float(values.min()) if name=="Soil K" else 0
    data = _layer(layer,palette,units,low,max(low+1e-8,float(np.percentile(values,98))),digits)
    ids = np.flatnonzero(maps.valid)
    data.update(width=layer.shape[1],height=layer.shape[0],
                values={str(i):f"{layer.flat[i]:.{digits}f}" for i in ids})
    ka,kb,key = [f"s10_{name}_{base.run.site}" for name in ("a","b","viewer")]
    def reset():
        st.session_state[ka] = int(np.nanargmax(base.rates))
        st.session_state[kb] = int(ids[np.argsort(base.rates.flat[ids])[len(ids)//2]])
    if not all(k in st.session_state and maps.valid.flat[st.session_state[k]] for k in (ka,kb)):
        reset()
    st.button("Find the highest loss (A) and a typical cell (B)", on_click=reset)
    target = st.radio("Click a coloured cell to move", ["A","B"], index=1, horizontal=True)
    def picked():
        cell = st.session_state[key].picked
        if isinstance(cell,int) and 0 <= cell < layer.size and maps.valid.flat[cell]:
            st.session_state[ka if target=="A" else kb] = cell
    viewer(data=dict(data,a=st.session_state[ka],b=st.session_state[kb]),key=key,on_picked_change=picked)
    st.caption("A starts at the highest loss and B near the median. The markers stay put when you change "
               "layers or inputs. + marks the upper colour limit. Check extreme values for channel effects.")
    with st.expander("Choose cells by number"):
        for letter,k in [("A",ka),("B",kb)]:
            rank = k+"_rank"
            st.session_state[rank] = int(np.searchsorted(ids,st.session_state[k]))+1
            def change(field=k, rk=rank):
                st.session_state[field] = int(ids[st.session_state[rk]-1])
            st.number_input(f"Cell {letter} in grid order",min_value=1,max_value=len(ids),key=rank,on_change=change)
    table = {}
    for letter,k in [("A",ka),("B",kb)]:
        i = st.session_state[k]
        row,col = divmod(i,layer.shape[1])
        rate = base.rates.flat[i]
        kg = rate*maps.cell_ha*1000
        table[letter] = {"Row, column":f"{row}, {col}", "Soil K":f"{maps.K.flat[i]:.5f}",
                         "Terrain LS":f"{maps.LS.flat[i]:.2f}", "Loss (t/ha/yr)":f"{rate:,.2f}",
                         "Loss (kg/cell/yr)":f"{kg:,.2f}", "Saved if C halves (kg/yr)":f"{kg/2:,.2f}"}
    st.table(pd.DataFrame(table))
    st.write(f"One cell covers **{maps.cell_ha*10000:g} m²**. Across all modelled cells, the median is "
             f"**{np.nanmedian(base.rates):.2f}** and the mean is **{np.nanmean(base.rates):.2f} t/ha/yr**. "
             f"Total gross loss is **{base.total:,.1f} t/yr**.")
    with st.expander("Compare your inputs with the supplied example"):
        st.write("Replace one factor at a time on the same "
                 f"{base.comparison.common_ha.iloc[0]:.2f} ha. The order affects each step’s contribution.")
        st.dataframe(base.comparison.rename(columns={"step":"Change","mean_t_ha_yr":"Mean (t/ha/yr)",
                     "total_t_yr":"Total (t/yr)","change_t_yr":"Difference (t/yr)","common_ha":"Area (ha)"}).round(2),
                     hide_index=True)


def map_image(layer, palette, limit, label, digits=1):
    image = _layer(layer,palette,label,0,max(1e-8,limit),digits)
    st.image(b64decode(image["png"].split(",",1)[1]), width="stretch", alt=f"{label}, range {image['lo']} to {image['hi']}.")
    st.caption(f"Light to dark · {image['lo']} to {image['hi']} {label}")


def test(base):
    st.subheader("Can you save 20% by treating just 20%?", anchor=False)
    st.write("Keep the first two sliders at 20% and 50%. Try a random layout, then choose which "
             "cells to treat first. Only the selected cells receive better cover.")
    strategy = st.radio("Priority rule", list(base.orders), horizontal=True)
    left,right = st.columns(2)
    budget = left.slider("Area to treat (%)",0,100,20)
    effect = right.slider("Reduction in C on treated cells (%)",0,100,50)
    target = st.slider("Target reduction across the orchard (%)",1,100,20)
    plan = simulate(base,strategy,budget,effect,target)
    ha = base.run.maps.cell_ha
    selected_share = base.curves[strategy][plan.count]
    st.write(f"**{plan.count:,} cells · {plan.count*ha:.3f} ha** account for **{selected_share:.1%}** "
             f"of initial loss. Reducing C there by {effect}% saves **{plan.saved:,.1f} t/yr**.")
    feedback = st.success if plan.reduction >= target-1e-10 else st.info
    if plan.needed is None:
        feedback(f"{plan.reduction:.2f}% avoided. Even treating every cell falls short of {target}%. "
                 "Increase the improvement in C or lower the goal.")
    else:
        status = "Goal reached" if plan.reduction >= target-1e-10 else "Below target"
        feedback(f"{status} · {plan.reduction:.2f}% avoided. This order needs at least "
                 f"{plan.needed:,} cells ({plan.needed*ha:.3f} ha) to meet the goal.")
    view = st.radio("Your plan",["Treated cells","Initial","Remaining","Avoided"],horizontal=True)
    if view=="Treated cells":
        mask = np.where(base.run.maps.valid,plan.treated.astype(float),np.nan)
        map_image(mask,"Oranges",1,"treatment flag",0)
        st.caption("Orange cells receive the treatment. Pale cells stay unchanged.")
    else:
        layer = {"Initial":base.rates,"Remaining":plan.remaining,"Avoided":plan.avoided}[view]
        map_image(layer,"YlGn" if view=="Avoided" else "YlOrRd",float(np.nanpercentile(base.rates,98)),"t/ha/yr")
    st.plotly_chart(curve_chart(base,plan),theme=None,config={"displayModeBar":False},
                    alt=f"{strategy} avoids {plan.reduction:.2f}% with a target of {target}%.")
    st.caption("The orange dot marks your plan. The dashed line marks your goal. "
               "Random placement uses a fixed draw so you can repeat the comparison.")
    st.write(" · ".join(f"{key} **{value:.1f}%**" for key,value in plan.reductions.items()))
    return plan


def stress_test(base, args, plan):
    models = compare(*args)
    result, votes, fixed = evaluate(models,plan)
    meta = models.data.meta
    st.write("The eight combinations use two rainfall energy equations, two soil estimates and two "
             "slope equations. The selected treatment cells, C, P and percentage cut stay fixed.")
    st.caption(f"Rain · {meta['record']} ({meta['years']}). Soil · {meta['soil']}. Terrain · {meta['terrain']}. "
               "When saved pairs are unavailable the lab rebuilds the teaching pairs. These replace manual "
               "R and single maps for this comparison only.")
    if base.run.site == "SantaCruz" and "Hypothetical" in meta["scenario"]:
        st.info("Here the Montefrío teaching storms are applied to Santa Cruz terrain as a hypothetical scenario.")
    st.write(f"Compared on **{meta['area_ha']:.3f} ha** in common, including "
             f"**{fixed.sum()*models.data.ha:.3f} ha** of your treatment. "
             f"Initial gross loss ranges from **{result.total_t_yr.min():,.1f} to "
             f"{result.total_t_yr.max():,.1f} t/yr**.")
    if fixed.sum() != plan.count:
        st.warning(f"{plan.count-int(fixed.sum())} treated cells lie outside the common area. "
                   "They are left out without replacing them.")
    st.metric("Formulations meeting your goal", f"{result.goal_met.sum()} of 8")
    st.write(f"The same plan avoids **{result.reduction_pct.min():.2f}% to "
             f"{result.reduction_pct.max():.2f}%** of loss. These eight results are a sensitivity "
             "check, not the probability of success.")
    view = st.radio("Explore the eight maps", ["Priority votes","Mean loss","Highest minus lowest"],horizontal=True)
    arr = np.full(models.data.mask.shape,np.nan)
    arr[models.data.mask] = {"Priority votes":votes,"Mean loss":models.mean,
                             "Highest minus lowest":models.spread}[view]
    if view == "Priority votes":
        map_image(arr,"Purples",8,"votes",0)
        st.write(f"Each formulation independently picks its highest-loss cells over the same area. "
                 f"All eight pick **{(votes==8).sum()*models.data.ha:.3f} ha**. "
                 "The votes describe their preferred locations. Your plan stays fixed for the test.")
        st.caption("A uniform positive R scales the whole map without changing the order, "
                   "so each K and LS pair votes twice.")
    else:
        map_image(arr,"YlOrRd",float(np.nanpercentile(arr,98)),"t/ha/yr")
    st.dataframe(result.rename(columns={"total_t_yr":"Initial t/yr","avoided_t_yr":"Avoided t/yr",
                 "mean_t_ha_yr":"Mean t/ha/yr","reduction_pct":"Avoided %","goal_met":"Goal met",
                 "relocated_ha":"Area to move (ha)"}).round(3))
    st.caption("Area to move is the area you would relocate to match each formulation’s preferred cells.")
    return models


def decide(base, args, plan):
    s = plan.settings
    st.subheader("Would you recommend this plan?", anchor=False)
    st.write(f"**{base.run.site} · {s['strategy']}**. Treat {plan.count*base.run.maps.cell_ha:.3f} ha "
             f"and reduce C there by {s['effectiveness']}%. The estimate goes from "
             f"**{base.total:,.1f} to {base.total-plan.saved:,.1f} t/yr** "
             f"({plan.reduction:.2f}% avoided against a {s['target']}% goal).")
    models = None
    if st.toggle("Test this same plan with eight formulations"):
        models = stress_test(base,args,plan)
    st.write("Which cells would you visit before committing funds? Check whether the proposed locations "
             "are accessible, can support cover and form workable patches. The model assumes equal cost "
             "per hectare and equal effectiveness on every selected cell.")
    with st.expander("Save the plan for the Start 11 notebook"):
        st.write("Extract the ZIP into iMPACT-Start/results. In notebook 11 choose the same orchard and "
                 "select baseline or scenario. Both maps describe gross hillslope loss. The ZIP also "
                 "contains the treatment mask, K, LS, avoided loss and the input comparison.")
        if models is not None:
            st.caption("The download also includes the eight results, common-area settings, votes, mean and spread.")
        if st.checkbox("Prepare the download", key=f"s10_download_{base.run.site}"):
            filename, data = archive(base,plan,models)
            st.download_button("Download maps and results", data, file_name=filename, mime="application/zip")
    st.info("Soil removed from a hillslope can settle before it reaches a stream. "
            "In Start 11, follow that sediment to the outlet.")
    finish("Start 10","pages/11_S11_Sediment_Yield.py","Next · Start 11 · Follow soil to the outlet")


def main():
    first, second, third, fourth = lesson_header(
        "Start 10", "Map where soil loss is greatest",
        "You can improve cover on one fifth of an orchard. Can you cut gross soil loss by 20%?",
        "Soil erosion modelling · RUSLE", ["Read","Map","Test","Decide"], "🧮")
    with first:
        read()
    with second:
        st.subheader("Where would you start?",anchor=False)
        try:
            base, args = inputs()
        except (ValueError, OSError, KeyError) as exc:
            st.error(f"Check the selected inputs or return to the supplied maps. {exc}")
            return
        inspect(base)
    with third:
        plan = test(base)
        site = base.run.site
        st.session_state[f"water_maps_{site}"] = (base.rates, plan.remaining, plan.settings, base.run.record)
        st.session_state[f"s10_reference_{site}"] = base.run
        st.session_state["routing_site"] = site
        st.caption("Start 11 can now compare this plan with its baseline in the same session.")
    with fourth:
        decide(base,args,plan)


if __name__ == "__main__":
    main()
