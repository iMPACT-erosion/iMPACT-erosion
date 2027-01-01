"""Start 10 · A single treatment footprint for maps, export and model comparisons."""
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from iMPACTools import multimodel as mm, rusle_lab as lab, structural


def sources(root, site):
    start = root / "iMPACT-Start" / "results"
    test = root / "iMPACT-Test" / "results"
    rain = {}
    for path in sorted(start.glob("R_*/annual.csv"), reverse=True):
        try:
            name, years, value = lab.rain_summary(path)
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            continue
        if ((site == "Montefrio" and name.startswith("Example_10min_")) or
                (site == "SantaCruz" and name.endswith("_Cordoba.xlsx"))):
            rain[f"{path.parent.name} · {value:.1f} · {years}"] = path
    def saved(pattern):
        return {p.parent.name: p for p in sorted(start.glob(site+pattern), reverse=True)}
    soil = saved("_K_*/K_factor.xlsx")
    for p in sorted(test.glob(site+"_Interpolation_*/K_factor_interpolated_map(*).tif")):
        soil[f"{p.parent.name} · {p.stem}"] = p
    return dict(rain=rain, soil=soil, ls=saved("_LS_*/LS_factor.tif"), cp=saved("_CP_*/summary.csv"))


def stamps(selection):
    paths = []
    for key in ("rain", "soil", "ls", "cp"):
        path = selection[key]
        if path:
            paths.append(path)
            if key in ("ls", "soil"):
                paths.append(path.with_name("LS_quadratic.tif" if key=="ls" else "calculation.csv"))
    return tuple(p.stat().st_mtime_ns if p.exists() else None for p in paths)


def baseline(root, selection, r, c, p):
    run = lab.load_inputs(root, selection, r, c, p)
    rates = run.R * run.maps.K * run.maps.LS * run.C * run.P
    cells = np.flatnonzero(run.maps.valid)
    total = rates.flat[cells].sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("The challenge needs a positive, finite initial loss.")
    orders = {"Random": np.random.RandomState(42).permutation(cells)}
    for name, layer in [("Highest K", run.maps.K), ("Highest LS", run.maps.LS),
                        ("Highest loss first", rates)]:
        orders[name] = cells[np.argsort(-layer.flat[cells], kind="stable")]
    curves = {}
    for name, order in orders.items():
        curves[name] = np.r_[0., np.cumsum(rates.flat[order])/total]
        curves[name][-1] = 1.
    return SimpleNamespace(run=run, rates=rates, orders=orders, curves=curves,
                           total=total*run.maps.cell_ha, comparison=lab.compare_reference(root,run,rates))


def simulate(base, strategy, budget, effectiveness, target):
    order = base.orders[strategy]
    count = round(len(order)*budget/100)
    treated = np.zeros(base.rates.shape, dtype=bool)
    treated.flat[order[:count]] = True
    remaining = base.rates.copy()
    remaining[treated] *= 1-effectiveness/100
    avoided = base.rates-remaining
    reductions = {key: values[count]*effectiveness for key, values in base.curves.items()}
    needed = None if effectiveness < target else int(np.searchsorted(
        base.curves[strategy]*effectiveness, target-1.e-10))
    settings = dict(strategy=strategy, budget=budget, effectiveness=effectiveness, target=target)
    return SimpleNamespace(settings=settings, treated=treated, remaining=remaining, avoided=avoided,
                           saved=np.nansum(avoided)*base.run.maps.cell_ha, count=count,
                           reduction=reductions[strategy], reductions=reductions, needed=needed)


def ensemble(root, base, selection):
    run = base.run
    ls = structural.paired_ls(root, run, selection["ls"])
    pairs = mm.prepare(root, run, selection, *ls)
    models = {(r,k,s): pairs.R[r]*pairs.K[k]*pairs.LS[s]*run.C*run.P
              for r,k,s in product(pairs.R,pairs.K,pairs.LS)}
    return mm.summarise(pairs, models)


def evaluate(models, plan):
    # Keep the actual treatment locations even when the common area is smaller.
    fixed = plan.treated[models.data.mask]
    picks = np.zeros_like(models.rates, dtype=bool)
    np.put_along_axis(picks, models.ranks[:, :fixed.sum()], True, axis=1)
    results = models.table.copy()
    saved = models.rates[:, fixed].sum(axis=1) * (plan.settings["effectiveness"]/100)
    results["avoided_t_yr"] = saved * models.data.ha
    results["reduction_pct"] = 100*results.avoided_t_yr/results.total_t_yr
    results["goal_met"] = results.reduction_pct >= plan.settings["target"]-1e-10
    results["relocated_ha"] = (picks & ~fixed).sum(axis=1)*models.data.ha
    return results, picks.sum(axis=0), fixed


def archive(base, plan, models=None):
    run = base.run
    buf = BytesIO()
    name = f"{run.site}_RUSLE_Streamlit"
    with TemporaryDirectory() as work, ZipFile(buf,"w",ZIP_DEFLATED) as z:
        dest = Path(work)/name
        lab.save_decision(dest, run, base.rates, plan.remaining, base.orders[plan.settings["strategy"]],
                          plan.settings, base.comparison)
        if models is not None:
            results, votes, fixed = evaluate(models,plan)
            results.to_csv(dest/"models.csv",index_label="model")
            pd.DataFrame([{**models.data.meta, **plan.settings, "common_treated_ha":fixed.sum()*models.data.ha}]).to_csv(
                dest/"ensemble_settings.csv",index=False)
            for key, values, units in [("votes",votes,"model count"),("mean",models.mean,"t/ha/yr"),
                                       ("spread",models.spread,"t/ha/yr")]:
                layer = np.full(base.rates.shape, np.nan)
                layer[models.data.mask] = values
                lab.write_layer(dest/f"{key}.tif",run.maps.grid,layer,run.site,units)
        for file in dest.iterdir():
            z.write(file,f"{name}/{file.name}")
    return name+".zip", buf.getvalue()


def curve_chart(base, plan):
    fig = go.Figure()
    n = len(base.orders["Random"])
    ids = np.unique(np.r_[np.linspace(0,n,min(n+1,501),dtype=int),plan.count])
    for (name, curve), colour in zip(base.curves.items(),["#a0a9b5","#c48c36","#518ec7","#219987"]):
        active = name==plan.settings["strategy"]
        fig.add_scatter(x=100*ids/n,y=curve[ids]*plan.settings["effectiveness"],name=name,
                        mode="lines",line=dict(color=colour,width=4 if active else 1.8),
                        hovertemplate="%{x:.1f}% treated · %{y:.1f}% avoided<extra>"+name+"</extra>")
    fig.add_hline(y=plan.settings["target"],line_dash="dash",line_color="#d86938",line_width=2)
    fig.add_scatter(x=[100*plan.count/n],y=[plan.reduction],mode="markers",name="Your plan",
                    marker=dict(size=11,color="#e96b31",line=dict(width=1,color="white")))
    fig.update_xaxes(title_text="Hillslope area treated (%)",range=[-2,102])
    fig.update_yaxes(title_text="Gross loss avoided (%)",range=[-2,1.08*max(plan.settings["target"],plan.settings["effectiveness"])])
    return fig.update_layout(height=370,margin=dict(l=56,r=12,t=12,b=132),
                             legend=dict(orientation="h",y=-.3,yanchor="top",font_size=11))


def equation_svg(c,p):
    rate = 700*.03*2*c*p
    tiles = []
    for i,(symbol,title,value) in enumerate([("R","Rain","700"),("K","Soil","0.03"),("LS","Terrain","2"),
                                              ("C","Cover",f"{c:.2f}"),("P","Practice",f"{p:.2f}")]):
        x = 44+90*i
        fill = "#f7e2c9" if i>=3 else "#dbefea"
        tiles.append(f'<rect x="{x-37}" y="10" width="74" height="93" rx="9" fill="{fill}"/>'
                     f'<text x="{x}" y="38" font-size="21">{symbol}</text>'
                     f'<text x="{x}" y="61" font-size="14">{title}</text><text x="{x}" y="87">{value}</text>')
        if i<4:
            tiles.append(f'<text x="{x+45}" y="61">×</text>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 448 168">
    <rect width="448" height="168" rx="12" fill="#f3f8f6"/>
    <g fill="#163e46" font-family="sans-serif" font-size="17" font-weight="600" text-anchor="middle">
    {''.join(tiles)}<text x="224" y="142" font-size="21">A = {rate:.2f} t/ha/yr</text></g></svg>"""
