"""Input provenance, comparisons and management decisions for iMPACT-Start 10."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from .catchment_maps import choose_case, load_rusle_maps, plot_maps, save_maps, write_layer
from .management import choose_management, load_management
from .topography import choose_ls


def rain_summary(path):
    frame = pd.read_csv(path)
    sources = frame.source.unique()
    if len(sources) != 1 or frame.year.duplicated().any():
        raise ValueError('Check rainfall source and years.')
    keep = (frame.usable == True) & (frame.expected == frame.observed) & np.isfinite(frame.annual_R)
    years = frame.loc[keep, 'year'].astype(str)
    values = frame.loc[keep, 'annual_R']
    if values.empty or (values < 0).any() or values.mean() <= 0:
        raise ValueError('No positive mean R from usable years.')
    return str(sources[0]), ', '.join(years), float(values.mean())


def choose_inputs(root):
    start = root / 'iMPACT-Start' / 'results'
    test = root / 'iMPACT-Test' / 'results'
    case = choose_case(root / 'Case_studies')
    def menu(label):
        return w.Dropdown(description=label, layout=w.Layout(width='95%'))
    rain, soil = menu('R · rain'), menu('K · soil')

    def update(change=None):
        site = case.value
        options = [('Manual R', None)]
        for path in sorted(start.glob('R_*/annual.csv'), reverse=True):
            try:
                source, years, value = rain_summary(path)
            except (OSError, ValueError, AttributeError, TypeError):
                continue
            if (site == 'Montefrio' and source.startswith('Example_10min_')) or (
                    site == 'SantaCruz' and source.endswith('_Cordoba.xlsx')):
                options.append((f'{path.parent.name} · {value:.1f} · {years}',path))
        rain.options = options
        rain.index = 0
        points = sorted(start.glob(site+'_K_*/K_factor.xlsx'),reverse=True)
        grids = sorted(test.glob(site+'_Interpolation_*/K_factor_interpolated_map(*).tif'),reverse=True)
        soil.options = ([('Supplied IDW map', None)]
                        + [('Start 7 · IDW² · '+p.parent.name,p) for p in points]
                        + [(p.stem+' · '+p.parent.name,p) for p in grids])
        soil.index = 0
    update()
    case.observe(update,names='value')
    display(rain,soil)
    ls = choose_ls(root,case)
    cp = choose_management(root,case)
    return dict(site=case, rain=rain, soil=soil, ls=ls, cp=cp)


def values(widgets):
    return {name: widget.value for name,widget in widgets.items()}


def load_inputs(root, selection, R, C, P):
    site, rain, soil, ls, cp = (selection[k] for k in ('site','rain','soil','ls','cp'))
    folder = root / 'Case_studies' / site
    maps = load_rusle_maps(folder,ls_path=ls,k_path=soil)
    ls_source = ls.parent.name if ls else 'Supplied LS map'
    source, years = 'Manual', ''
    if rain:
        source, years, R = rain_summary(rain)
    if cp:
        C,P = load_management(cp,site,ls_source,R)
        if soil:
            print('Custom K differs in source from the supplied map used in notebook 9.')
    if not (np.isfinite(R) and R > 0 and 0 < C <= 1 and 0 < P <= 1):
        raise ValueError('Use positive R and 0 < C, P ≤ 1.')
    method = 'IDW' if not soil else ('IDW power 2' if soil.suffix=='.xlsx' else soil.stem)
    record = dict(site=site,R=R,C=C,P=P,R_source=source,R_years=years,
                  R_run=rain.parent.name if rain else 'Manual',K_method=method,
                  K_source=str(soil.relative_to(root) if soil.is_relative_to(root) else soil.relative_to(soil.parent.parent)) if soil else 'Supplied IDW map',
                  LS_source=ls_source,CP_source=cp.parent.name if cp else 'Manual',
                  grid_crs=str(maps.grid['crs']),area_ha=maps.area)
    print(f'{site} | {maps.grid["crs"]} | {maps.cell_ha:.4f} ha per cell')
    print(f'{maps.area:.2f} of {maps.catchment:.2f} ha modelled ({maps.area/maps.catchment:.1%})')
    print(f'R = {R:.2f} · {source} {years}')
    print(f'K · {record["K_source"]} | LS · {ls_source}')
    print(f'C = {C:.5f} | P = {P:.3f} · {record["CP_source"]}')
    return SimpleNamespace(maps=maps, R=R,C=C,P=P,record=record,site=site)


def compare_reference(root, run, A):
    ref = load_rusle_maps(root/'Case_studies'/run.site)
    common = ref.valid & run.maps.valid
    if not common.any():
        raise ValueError('No overlap with the supplied reference.')
    k,ls = ref.K[common],ref.LS[common]
    chosen_k,chosen_ls = run.maps.K[common],run.maps.LS[common]
    stages = [('Supplied example',700*k*ls*.20),
              ('Change R',run.R*k*ls*.20),
              ('Then K',run.R*chosen_k*ls*.20),
              ('Then LS',run.R*chosen_k*chosen_ls*.20),
              ('Then C',run.R*chosen_k*chosen_ls*run.C),
              ('Then P',A[common])]
    frame = pd.DataFrame({'step':[name for name,_ in stages],
                          'mean_t_ha_yr':[v.mean() for _,v in stages],
                          'total_t_yr':[v.sum()*ref.cell_ha for _,v in stages]})
    frame['change_t_yr'] = frame.total_t_yr.diff().fillna(0)
    frame['common_ha'] = common.sum()*ref.cell_ha
    return frame


def decision_lab(A, cell_ha, orders, simulate):
    controls = dict(strategy=w.Dropdown(description='Priority', options=list(orders)),
                    budget=w.IntSlider(value=20,description='Area (%)',continuous_update=False),
                    effectiveness=w.IntSlider(value=50,description='C cut (%)',continuous_update=False),
                    target=w.IntSlider(min=1,max=100,value=20,description='Goal (%)',continuous_update=False))
    total = np.nansum(A)
    limit = np.nanpercentile(A,98)
    curves = {key:np.r_[0,np.cumsum(A.flat[order])/total] for key,order in orders.items()}
    for curve in curves.values():
        curve[-1] = 1.
    n = len(next(iter(orders.values())))
    x = np.arange(n+1)*100/n

    def update(strategy,budget,effectiveness,target):
        scenario = simulate(strategy,budget,effectiveness)
        avoided = A-scenario
        count = round(n*budget/100)
        reduction = 100*np.nansum(avoided)/total
        plot_maps([(A,'Initial loss (t/ha/yr)','YlOrRd',0,limit),
                   (scenario,'Remaining (t/ha/yr)','YlOrRd',0,limit),
                   (avoided,'Avoided (t/ha/yr)','YlGn',0,limit)])
        fig, ax = plt.subplots(figsize=(8,3.2),layout='constrained')
        for label,y in curves.items():
            ax.plot(x,y*effectiveness,label=label,lw=2.8 if label==strategy else 1.4)
        ax.axhline(target,ls='--',color='#374450',label='Goal')
        ax.scatter(x[count],reduction,color='black',zorder=5,label='Your plan')
        ax.set(xlabel='Treated area (%)',ylabel='Loss avoided (%)',xlim=(0,100),
               ylim=(0,max(target,effectiveness)*1.12))
        ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1))
        plt.show()
        plt.close(fig)
        print(f'{count*cell_ha:.2f} ha treated | {np.nansum(avoided)*cell_ha:.1f} t/yr avoided | '
              f'{reduction:.2f}% reduction | '+('Goal reached' if reduction+1e-10>=target else 'Below goal'))
        if effectiveness < target:
            print('Even treating every cell falls short. Increase the C cut or lower the goal.')
        else:
            required = np.searchsorted(curves[strategy]*effectiveness, target-1.e-10)
            print(f'Minimum for this order: {required} cells ({x[required]:.2f}% of the area).')
    output = w.interactive_output(update,controls)
    display(w.VBox([w.HBox([controls['strategy'],controls['budget']]),
                    w.HBox([controls['effectiveness'],controls['target']]),output]))
    return controls


def save_decision(destination, run, A, remaining, order, settings, comparison):
    count = round(len(order)*settings['budget']/100)
    treated = np.full(A.shape,np.nan)
    treated[run.maps.valid] = 0
    treated.flat[order[:count]] = 1
    total = np.nansum(A)*run.maps.cell_ha
    after = np.nansum(remaining)*run.maps.cell_ha
    record = dict(**run.record, **settings,random_seed=42,baseline_t_yr=total,
                  scenario_t_yr=after,avoided_t_yr=total-after,reduction_pct=100*(1-after/total),
                  treated_ha=count*run.maps.cell_ha)
    save_maps(destination,run.maps.grid,dict(baseline=A,scenario=remaining,avoided=A-remaining),
              record,'t/ha/yr')
    comparison.to_csv(destination/'comparison.csv',index=False)
    for name, layer, units in [('K',run.maps.K,'t ha h / (ha MJ mm)'),
                               ('LS',run.maps.LS,'dimensionless'),('treated',treated,'0 or 1')]:
        write_layer(destination/(name+'.tif'),run.maps.grid,layer,run.site,units)
