"""Paired seasonal gross-loss comparisons for the optional Explore 5 challenge."""
from pathlib import Path
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from IPython.display import display

from . import calibrated_baseline, climate_loss
from .catchment_maps import write_layer

LABELS = ['Reference', 'Calibrated']
CLASSES = ['Neither', 'Reference only', 'Calibrated only', 'Both']


def is_calibrated(folder):
    if folder is None:
        return False
    return str(pd.read_csv(folder/'summary.csv').iloc[0].origin).startswith('Test 9 ·')


def selector(root, land):
    menu = w.Dropdown(description='Compare', layout=w.Layout(width='95%'))

    def update(change=None):
        options = [('Off · keep the core experiment', None)]
        if is_calibrated(land.value):
            options.append(('Selected calibrated baseline vs supplied reference', land.value))
        else:
            for _, path in land.options:
                if is_calibrated(path):
                    options.append(('Calibrated Explore 2 · '+path.name, path))
            options.extend(calibrated_baseline.calibration_choices(root, 'Montefrio'))
        menu.options = options
        menu.index = 0

    land.observe(update, names='value')
    update()
    display(menu)
    return menu


def prepare(root, land, base, choice):
    if choice is None:
        return None
    if isinstance(choice, Path) and choice.name.startswith('Montefrio_Baseline_'):
        if not is_calibrated(choice):
            raise ValueError('Choose a calibrated Explore 2 baseline.')
        cal = base if choice == land else climate_loss.landscape(root, choice)
        ref = climate_loss.landscape(root, None) if choice == land else base
        metadata = pd.read_csv(choice/'source.csv').iloc[0].dropna().to_dict()
    else:
        ref = base
        supplied = ref if land is None else climate_loss.landscape(root, None)
        cal = calibrated_baseline.apply(root, supplied, choice)
        metadata = cal.metadata
    if (ref.site != cal.site or not np.isclose(ref.ha,cal.ha)
            or any(ref.grid[k] != cal.grid[k] for k in ('crs','transform','height','width'))):
        raise ValueError('Compare the same orchard on aligned grids.')
    common = ref.valid & cal.valid
    if not common.any() or any(np.sum(m.A[common])<=0 for m in (ref,cal)):
        raise ValueError('Both models need positive loss on common hillslopes.')
    print(f"Reference: {ref.source} | Calibrated: {cal.source} · {metadata['model']}")
    print(f"Common area {common.sum()*ref.ha:.4f} ha | {metadata['objective']}")
    return SimpleNamespace(models=(ref,cal),mask=common,metadata=metadata)


def compare(pair, simulate, plan):
    mask = pair.mask
    rows, histories, maps = [], [], []
    for label,model in zip(LABELS,pair.models):
        monthly, _, scenario = simulate(**plan, base=model)
        before = model.A[mask].sum()*model.ha
        after = scenario[mask].sum()*model.ha
        monthly['delta_t_yr'] = before*(monthly.RC1-monthly.RC0)/monthly.RC0.sum()
        if not (np.isclose(monthly.RC0.sum(),model.R*model.C)
                and np.isclose(monthly.delta_t_yr.sum(),after-before)):
            raise ValueError('Check monthly and annual totals on the shared footprint.')
        threshold = plan['threshold']
        high0,high1 = model.A[mask]>threshold,scenario[mask]>threshold
        rows.append(dict(model=label,baseline_t_yr=before,scenario_t_yr=after,
                         delta_t_yr=after-before,change_pct=100*(after/before-1),
                         above_ha=high1.sum()*model.ha,up_ha=(~high0 & high1).sum()*model.ha,
                         down_ha=(high0 & ~high1).sum()*model.ha))
        histories.append(monthly)
        maps.append(scenario)
    flags = (maps[0]>threshold).astype(int)+2*(maps[1]>threshold).astype(int)
    return SimpleNamespace(table=pd.DataFrame(rows).set_index('model'),months=histories,
                           flags=np.where(mask,flags,np.nan),maps=maps,plan=plan.copy())


def studio(pair, simulate, controls):
    if pair is None:
        print('Optional comparison off. Continue to the arithmetic check.')
        return

    def draw(**plan):
        result = compare(pair,simulate,plan)
        fig,(a,b) = plt.subplots(1,2,figsize=(11,4.2),layout='constrained',width_ratios=[1.25,1])
        x = np.arange(12)
        for i,(label,month) in enumerate(zip(LABELS,result.months)):
            a.bar(x+(i-.5)*.4,month.delta_t_yr,.4,color=['#275f86','#b65727'][i],label=label)
        a.axhline(0,color='#304455',lw=.8)
        a.set(xticks=x,xticklabels=month.index,ylabel='Scenario − baseline (t/yr)',
              title='Monthly contributions to annual change')
        a.tick_params(axis='x',rotation=45)
        a.legend(fontsize=8)
        colors = ['#dfe5e7','#275f86','#b65727','#246852']
        b.imshow(result.flags,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(5)-.5,4),
                 interpolation='nearest')
        b.set_title(f"Scenario above {plan['threshold']:g} t/ha/yr")
        b.set_axis_off()
        b.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,CLASSES)],
                 loc='upper center',bbox_to_anchor=(.5,0),ncol=2,fontsize=8)
        plt.show()
        plt.close(fig)
        display(result.table.round(3))
        diff = np.isin(result.flags,[1,2]).sum()*pair.models[0].ha
        print(f'Different threshold decisions on {diff:.3f} ha of shared hillslopes.')
    out = w.interactive_output(draw,controls)
    display(w.VBox([w.HBox([controls['method'],controls['shift']]),
                    w.HBox([controls['fixed'],controls['threshold']]),out]))


def save(destination,pair,simulate,plan,methods):
    folder = destination/'paired_models'
    folder.mkdir()
    result = compare(pair,simulate,plan)
    ref = pair.models[0]
    tables = [compare(pair,simulate,dict(plan,method=name)).table for name in methods]
    pd.concat(tables,keys=methods,names=['method','model']).to_csv(folder/'methods.csv')
    pd.concat(result.months,keys=LABELS,names=['model','month']).to_csv(folder/'monthly.csv')
    settings = []
    for name,model,scenario in zip(LABELS,pair.models,result.maps):
        settings.append(dict(model=name,source=model.source,R=model.R,C=model.C,P=model.P,
                             area_ha=pair.mask.sum()*model.ha,**plan))
        for kind,values in [('baseline',model.A),('scenario',scenario)]:
            write_layer(folder/f'{name.lower()}_{kind}.tif',ref.grid,
                        np.where(pair.mask,values,np.nan),ref.site,'t/ha/yr')
    pd.DataFrame(settings).to_csv(folder/'settings.csv',index=False)
    pd.DataFrame([pair.metadata]).to_csv(folder/'calibration.csv',index=False)
    write_layer(folder/'agreement.tif',ref.grid,result.flags,ref.site,'0 neither, 1 reference, 2 calibrated, 3 both')
