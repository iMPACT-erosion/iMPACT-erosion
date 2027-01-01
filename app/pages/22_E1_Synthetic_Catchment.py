"""Explore 1 · Build a valley, place a gauge and isolate the effect of relief."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lesson_ui import finish, lesson_header, predict
from catchment_viewer import viewer as outlet_viewer
from field_viewer import viewer as cell_viewer
import synthetic_experiment as lab


def read(m):
    st.subheader("Where would you put a gauge?",anchor=False)
    st.write("A farmer wants to monitor runoff from **50 hectares**. Rotate this invented valley "
             "and follow the blue main branch. Where might a tributary make the gauge area jump?")
    st.plotly_chart(lab.surface(m),config={"displayModeBar":False})
    st.caption(f"Your valley from Build · {m.relief} m of relief · 10 m cells. Heights are exaggerated for display. "
               f"The largest outlet collects {m.areas[0]:.2f} ha of the {m.raw.size*m.cell_ha:.2f} ha grid.")
    predict("Each square is 10 m by 10 m. How many squares drain to a gauge covering 50 ha?",
            {"500":"Each hectare contains 100 of these squares.",
             "5,000":"","50,000":"Each square covers 100 m². One hectare contains 10,000 m²."},
            "5,000","Each cell contributes 0.01 ha. The outlet cell counts too.","e1_count")
    st.write("In Build, try to reach 50 ha. In Test, double the height of every cell and "
             "find out whether the same land drains to your gauge.")


def move_to(key,index):
    st.session_state[key] = int(index)


def build():
    st.subheader("Build a valley and find 50 ha",anchor=False)
    a,b,c = st.columns(3)
    seed = a.slider("Landscape seed",1,100,12)
    relief = b.slider("Relief (m)",20,160,80,10)
    rough = c.slider("Roughness",0,15,5)
    st.caption("The seed recreates a pattern of hills. Roughness changes their size relative to the valley. "
               "Relief is the difference between the highest and lowest original elevations. See Read for the 3D view.")
    m,payload = lab.valley(seed,relief,rough)
    tag = f"e1_{seed}_{rough}"
    key,chart = tag+"_step",tag+"_map"
    last = len(m.path)-1
    j = int(np.argmax(m.areas[:-1]-m.areas[1:]))
    best = int(np.argmin(abs(m.areas-50)))
    a,b,c = st.columns(3)
    a.button("Largest outlet",on_click=move_to,args=(key,0))
    b.button("At biggest junction",on_click=move_to,args=(key,j))
    c.button("One step above",on_click=move_to,args=(key,j+1))
    if key not in st.session_state:
        move_to(key,round(.25*last))
    i = st.slider("Steps upstream along the main branch",0,last,key=key)
    v = lab.sc.select(m,100*i/last)
    st.write("Move over the blue map to preview the boundary in gold. Click or tap to place the red gauge "
             "on the nearest point of the turquoise branch. The second map shows only land draining to it.")
    if outlet_viewer is not None:
        def pick():
            selected = st.session_state[chart].picked
            match = np.flatnonzero(m.path==selected)
            if len(match):
                move_to(key,match[0])
        outlet_viewer(data=dict(payload,initIdx=int(m.path[i])),key=chart,on_picked_change=pick)
    else:
        st.plotly_chart(go.Figure(go.Heatmap(z=np.where(v.mask,m.flow.z,np.nan),colorscale="Earth"))
                        .update_yaxes(autorange="reversed",scaleanchor="x"))
    st.write(f"**{v.area:.2f} ha** · {v.mask.sum():,} cells · **{v.area-50:+.2f} ha** from the target. "
             f"The gauge is {m.distance[i]:,.0f} m upstream at row {m.r[i]}, column {m.c[i]}.")
    if i==best:
        st.success("This is the closest area on this branch. Tributaries enter as whole groups of cells.")
    with st.expander("Check the closest site and the biggest jump"):
        st.write(f"Step **{best}** comes closest at **{m.areas[best]:.2f} ha**. "
                 f"Moving from step {j} to {j+1} removes **{m.areas[j]-m.areas[j+1]:.2f} ha**. "
                 "You leave the junction cell and the tributaries that enter it.")
        st.button("Go to the closest site",on_click=move_to,args=(key,best))
        st.caption("Try seed 1 and roughness 0. How close can you get now?")
    st.plotly_chart(lab.profile(m,i))
    st.caption(f"The gauge sits at {m.flow.z.flat[m.path[i]]:.1f} m. Moving upstream reduces area. "
               "The profile follows the largest incoming branch at every junction.")
    with st.expander("Check how the water is routed"):
        f = m.flow
        st.write("First fill enclosed depressions. Each cell then drains to its steepest downhill neighbour "
                 "among eight directions (D8). Across filled flats the model follows the filling route.")
        st.write(f"Area from the outlet count · **{f.d8.flat[m.path[i]]*m.cell_ha:.2f} ha**. "
                 f"Area from the delineated cells · **{v.area:.2f} ha**. "
                 f"All outlets together · **{f.d8[f.direction==0].sum()*m.cell_ha:.2f} ha**.")
        st.caption(f"Filling adds {np.sum(f.z-m.raw)*m.dx**2:,.0f} m³ to the digital surface. "
                   "This volume is a terrain correction, not a runoff estimate.")
    return v


def test(v):
    m = v.model
    st.subheader("What changes when the relief doubles?",anchor=False)
    st.write(f"Keep the gauge, valley shape and cell size fixed. Increase relief from **{m.relief} m** "
             f"to **{2*m.relief} m**. Predict the effect on the drainage boundary before checking the maps.")
    cutoff = st.select_slider("Exclude channels draining more than (ha)",
                              [.05,.1,.25,.5,1.,2.,5.,10.],value=.5)
    base,steep = lab.compare(m.seed,m.relief,m.roughness,v.i,cutoff)
    valid = np.isfinite(base)
    ids = np.flatnonzero(valid)
    st.write(f"**{v.area:.2f} ha** drain to the same outlet in both runs. "
             f"The hillslope comparison uses **{len(ids)*m.cell_ha:.2f} ha** in each.")
    st.caption("The model recalculates flow and checks every D8 direction. Doubling elevations preserves "
               "the order of downhill gradients. The slope length and steepness factor (LS) can still change.")
    layer = st.radio("Inspect the same cell on either map",["Original LS","Double relief LS"],horizontal=True)
    tag = f"e1_{m.seed}_{m.roughness}_{m.relief}_{v.i}_{cutoff}"
    key,chart = tag+"_cell",tag+"_inspect"
    peak = int(np.nanargmax(steep))
    if key not in st.session_state:
        move_to(key,peak)
    def pick():
        pos = st.session_state[chart].picked
        if isinstance(pos,int) and 0<=pos<valid.size and valid.flat[pos]:
            move_to(key,pos)
    st.button("Find the highest LS after doubling",on_click=move_to,args=(key,peak))
    index = st.session_state[key]
    limit = float(np.nanpercentile([base,steep],98))
    st.caption("Tap a coloured cell. The pink ring follows it across maps. Both use the same scale, "
               "capped at the pooled 98th percentile. Blank cells are outside the basin or in channels.")
    cell_viewer(data=lab.inspection(base if layer=="Original LS" else steep,index,limit),
                key=chart,on_picked_change=pick)
    r,c = divmod(index,m.raw.shape[1])
    st.write(f"**Row {r}, column {c}** · local LS **{base.flat[index]:.2f} → {steep.flat[index]:.2f}**. "
             f"The hillslope mean changes from **{np.nanmean(base):.2f} to {np.nanmean(steep):.2f}**.")
    st.caption("LS has no units. A higher LS increases gross soil loss when the other RUSLE factors stay fixed.")
    return cutoff,base,steep,index


def decide(v,cutoff,base,steep,index):
    st.subheader("Can better cover offset steeper slopes?",anchor=False)
    st.write("The original valley has a cover factor C of 0.20. On the steeper valley, lower C to "
             "protect the soil. Try to bring the mean loss within 5% of the original.")
    trial = st.slider("New C on the steeper valley",0.,.40,.20,.001,format="%.3f")
    run = lab.scenario(v,base,steep,trial)
    reference,untreated,managed = run.summary.mean_t_ha_yr
    change = 100*(managed/reference-1)
    fig = go.Figure(go.Bar(x=run.summary.mean_t_ha_yr,y=run.summary.scenario,orientation="h",
        text=run.summary.mean_t_ha_yr.round(2),textposition="outside",marker_color=["#4b91b6","#d8853a","#159681"]))
    fig.update_layout(height=235,margin=dict(l=4,r=8,b=5,t=5),yaxis_autorange="reversed",
                      xaxis_title="Mean gross soil loss (t/ha/yr)",xaxis_range=[0,1.35*max(reference,untreated,managed)])
    st.plotly_chart(fig)
    st.write(f"Original **{reference:.2f}** · doubled relief **{untreated:.2f}** · "
             f"your cover **{managed:.2f} t/ha/yr** ({change:+.1f}% vs original).")
    if abs(change)<=5:
        st.success("Within 5% of the original mean. Now check whether every cell recovered.")
    diff = run.rates["New cover"] - run.rates["Original"]
    st.write(f"At the ring in Test, loss changes by **{diff.flat[index]:+.2f} t/ha/yr**. "
             f"Across the hillslopes the largest absolute change is **{np.nanmax(abs(diff)):.2f} t/ha/yr**.")
    with st.expander("Reveal the cover factor that restores the mean"):
        residual = 700*.03*(run.required*steep-.20*base)
        st.write(f"Multiply 0.20 by the original mean LS divided by the new mean LS. "
                 f"That gives **C = {run.required:.5f}**. Even with this exact adjustment, the largest "
                 f"local difference is **{np.nanmax(abs(residual)):.2f} t/ha/yr**.")
    st.caption("Illustrative RUSLE factors · R = 700, K = 0.03 and P = 1. Gross hillslope loss excludes "
               "channel erosion, deposition and tillage. It does not measure sediment leaving the outlet.")
    with st.expander("Compare totals and save your valley"):
        st.dataframe(run.summary.round(4),hide_index=True)
        st.write("Save the terrain, filled surface, D8 accumulation, basin, both LS maps, branch profile, "
                 "settings and scenario results. The synthetic grid uses local metres.")
        if st.checkbox("Prepare ZIP"):
            st.download_button("Download the landscape",lab.archive(v,cutoff,base,steep,run),
                               file_name=f"Synthetic_{v.model.seed}_step{v.i}.zip",mime="application/zip")
    st.write("Which cells would you inspect before recommending a cover change? "
             "In Explore 2, check what happens when two scenarios cover different areas.")
    finish("Explore 1","pages/23_E2_Scenario_Baseline.py","Next · Explore 2 · A baseline for scenario comparisons")


def main():
    first,second,third,fourth = lesson_header(
        "Explore 1","Building a synthetic catchment",
        "Can two valleys drain the same area and still lose very different amounts of soil?",
        "A virtual valley",["Read","Build","Test","Decide"],"🏞️")
    with second:
        view = build()
    with first:
        read(view.model)
    with third:
        experiment = test(view)
        st.session_state["e1_landscape"] = (view,*experiment[:3])
    with fourth:
        decide(view,*experiment)


if __name__ == "__main__":
    main()
