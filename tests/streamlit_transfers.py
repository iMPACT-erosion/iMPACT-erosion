"""Exercise the actual page-to-page data transfers in a single Streamlit session."""
from streamlit_course import home, visit, check, lesson
import numpy as np
from io import BytesIO
from zipfile import ZipFile


def widget(items, label):
    return next(x for x in items if label in x.label)


def click(a, label):
    widget(a.button,label).click().run()
    check(a)


def course():
    a = home().run()
    check(a)
    for i in range(1,32):
        visit(a,i)
        state = a.session_state
        print("OPEN",i, [x.value for x in a.selectbox][:4],flush=True)
        if i==3:
            assert widget(a.selectbox,"Terrain").value=="Repeat the Start 2 fill"
            if any("Find a branch" in x.label for x in a.button):
                click(a,"Find a branch")
            widget(a.slider,"Area threshold").set_value(.75).run()
            check(a)
        if i==4:
            flow=state["s3_flow"]
            assert widget(a.slider,"Channel threshold").value==.75
            assert any(f"Selected outlet · row {flow['row']}, column {flow['col']}" in x.value for x in a.markdown)
        if i==6:
            field = widget(a.selectbox,"Rainfall record")
            field.select(field.options[0]).run()
            check(a)
        if i in (6,7,8,9):
            if i==9:
                ls=widget(a.selectbox,"Terrain from Start 8")
                ls.select(ls.options[1]).run()
                check(a)
            click(a, "Keep ")
        if i==10:
            for label in ("Start 6 · Rainfall","Start 7 · Soil","Start 8 · Terrain","Start 9 · Management"):
                factor=widget(a.selectbox,label)
                assert factor.options[1].startswith("This session")
                factor.select(factor.options[1])
            a.run()
            check(a)
            run=state["s10_reference_Montefrio"]
            assert run.R!=700 and run.record["K_source"]!="Supplied IDW map"
            assert run.record["LS_source"]!="Supplied LS map" and run.record["CP_source"]!="Manual"
            widget(a.toggle,"eight formulations").set_value(True).run()
            check(a)
        if i==11:
            assert widget(a.selectbox,"Start 10 · water").value.startswith("This session")
            assert widget(a.selectbox,"Start 5 · tillage").value.startswith("This session")
            site=state["s11_last_site"]
            assert np.allclose(state["s11_budget_"+site]["gross"],state["water_maps_"+site][1],equal_nan=True)
        if i==13:
            site=state["t1_last_site"]
            assert state["t2_run_"+site]["design"]==state["t1_plan_"+site][1]
        if i==14:
            assert widget(a.selectbox,"Starting map").value.startswith("Test 2")
        if i==15:
            assert widget(a.selectbox,"Start 11 budget").value.startswith("Start 11 · this session")
        if i==16:
            assert widget(a.toggle,"Keep the transport").value
        if i==17:
            settings=state["t6_analysis_"+state["t6_last_site"]]["settings"]
            assert settings["history"]==settings["snapshot"]=="session"
        if i==18:
            assert state["t7_last_site"]==state["t6_last_site"]
        if i==19:
            assert any("two Test 7 experiments" in x.value for x in a.success)
        if i==20:
            assert widget(a.selectbox,"Water equation").value==state["t8_analysis_"+state["t8_last_site"]]["model"].split("_")[0]
            click(a,"Freeze automatic")
        if i==21:
            assert any("Frozen" in str(x.value) for x in [*a.selectbox,*a.radio])
        if i==23:
            select=widget(a.selectbox,"Reference landscape")
            assert "your valley" in select.value
            select.select(next(s for s in select.options if "Start 10" in s and "Montefrio" in s)).run()
            check(a)
            assert np.allclose(state["e2_land"][0].A,state["water_maps_Montefrio"][0],equal_nan=True)
        if i==24:
            assert "Explore 2" in widget(a.selectbox,"Full modelled").value
            a.slider(key="e3_b").set_value(15).run()
            click(a,"Freeze this scenario")
        if i==25:
            assert widget(a.toggle,"frozen").value
            click(a,"Save comparison")
        if i==26:
            assert widget(a.selectbox,"Rainfall series").value==state["e4_bias"]["method"]
            click(a,"Save this trial")
            m=state["e5_trial"]["months"]
            r=state["e4_bias"]["monthly"]
            assert np.isclose(m.R1.sum()/m.R0.sum(),r["scenario"].sum()/r["validation"].sum())
        if i==27:
            assert widget(a.toggle,"saved").value
            click(a,"Save this plan")
            assert np.allclose(state["e6_plan"]["months"].R1,state["e5_trial"]["months"].R1)
        if i==28:
            assert "Saved" in widget(a.selectbox,"Starting point").value
            click(a,"Save comparison")
            assert np.allclose(state["e7_trial"]["months"].C_trial,state["e6_plan"]["months"].C_new)
        if i==29:
            assert widget(a.toggle,"saved").value
            widget(a.slider,"Annual budget").set_value(3500).run()
            click(a,"Save all")
            assert np.isclose(state["e8_budget"]["inputs"]["total"],np.nansum(state["e7_trial"]["climate"])*state["e7_trial"]["base"].ha)
        if i==30:
            assert widget(a.toggle,"saved").value
            widget(a.selectbox,"Paired draws").set_value(400)
            click(a,"Apply assumptions")
            click(a,"Save paired")
            assert state["e9_trial"]["decision"].budget==3500
        if i==31:
            assert "Explore 9" in widget(a.selectbox,"Evidence").value
            assert widget(a.slider,"Annual ceiling").value==3500
            click(a,"Save my decision")
            with ZipFile(BytesIO(state["e10_record"]["archive"])) as z:
                assert z.testzip() is None
                assert len(z.read("Montefrio_Decision_streamlit/losses.csv").splitlines())==401
        print("PASS",lesson(i),flush=True)


if __name__=="__main__":
    course()
