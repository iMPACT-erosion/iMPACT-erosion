"""Paired land allocation and cross-evaluation for the optional Explore 6 lab."""
from copy import copy
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from IPython.display import display

from . import climate_comparison as climate, calibrated_baseline, land_transition as land
from .catchment_maps import read_aligned_maps, write_layer
from .scenario_baseline import _check_units

LABELS = climate.LABELS


def _upstream(root, source):
    if source is None or not source.name.startswith('Montefrio_Climate_'):
        return source
    name = str(pd.read_csv(source/'summary.csv').iloc[0].baseline)
    if name.startswith('Montefrio_Baseline_'):
        path = root/'iMPACT-Explore'/'results'/name
        if not (path/'summary.csv').is_file():
            raise ValueError('Restore the original Explore 2 baseline or use a paired Explore 5 export.')
        return path
    return None


def selector(root, source):
    choices = [('Off · keep the core experiment', None)]
    if source is not None and (source/'paired_models').is_dir():
        choices.append(('Reuse both Explore 5 models and calendars', 'Explore 5'))
    else:
        try:
            upstream = _upstream(root,source)
        except ValueError as exc:
            print(exc)
            upstream = None
        else:
            if climate.is_calibrated(upstream):
                choices.append(('Selected calibration vs supplied reference',upstream))
            else:
                for path in sorted((root/'iMPACT-Explore'/'results').glob('Montefrio_Baseline_*'),reverse=True):
                    if (path/'summary.csv').exists() and climate.is_calibrated(path):
                        choices.append(('Explore 2 · '+path.name,path))
                choices.extend(calibrated_baseline.calibration_choices(root,'Montefrio'))
    menu = w.Dropdown(options=choices,description='Compare',layout=w.Layout(width='95%'))
    display(menu)
    return menu


def _restore(source,base):
    folder = source/'paired_models'
    settings = pd.read_csv(folder/'settings.csv',index_col='model')
    histories = pd.read_csv(folder/'monthly.csv',index_col=['model','month'])
    filenames = {label:label.lower()+'_baseline.tif' for label in LABELS}
    _check_units(folder,{f:'t/ha/yr' for f in filenames.values()},base.site)
    layers,grid = read_aligned_maps(folder,dict(core=(source/'baseline.tif').resolve(),**filenames))
    models,months = [],[]
    for label in LABELS:
        info = settings.loc[label]
        layer = layers[label]
        valid = np.isfinite(layer)
        if not np.isclose(valid.sum()*base.ha,info.area_ha):
            raise ValueError('Check the Explore 5 paired areas.')
        models.append(SimpleNamespace(A=layer,grid=grid,valid=valid,ha=base.ha,site=base.site,
                                      R=info.R,C=info.C,P=info.P,source=info.source))
        months.append(histories.loc[label].loc[land.MONTHS,['R0','R1','C']].copy())
    if not np.array_equal(models[0].valid,models[1].valid):
        raise ValueError('Explore 5 paired footprints differ.')
    meta = pd.read_csv(folder/'calibration.csv').iloc[0].dropna().to_dict()
    return models,months,meta


def prepare(root,source,base,monthly,choice):
    if choice is None:
        return None
    if choice == 'Explore 5':
        models,months,meta = _restore(source,base)
    else:
        upstream = _upstream(root,source)
        # A climate export contains a rate map, not the supplied orchard factor grids.
        partner = upstream if upstream is not None else source
        pair = climate.prepare(root,partner,base,choice)
        models,meta = pair.models,pair.metadata
        months = []
        for model in models:
            table = monthly.copy()
            table[['R0','R1']] *= model.R/base.R
            exposure = monthly.C * model.C/base.C
            if exposure.max()>1:
                exposure = model.C+(exposure-model.C)*(1-model.C)/(exposure.max()-model.C)
            table['C'] = exposure
            months.append(table)
    common = models[0].valid & models[1].valid
    shared = []
    for model,table in zip(models,months):
        if (len(table)!=12 or not np.isfinite(table.to_numpy()).all()
                or not table.C.between(0,1).all() or (table[['R0','R1']]<0).any().any()
                or not np.isclose(table.R0.sum(),model.R) or not np.isclose(table.R0@table.C,model.R*model.C)
                or model.C<=0 or (model.A[common]<0).any() or not model.A[common].sum()>0
                or not np.allclose(table.R0/model.R,monthly.R0/base.R)):
            raise ValueError('Check the gross source, historical rainfall and monthly cover factors.')
        view = copy(model)
        view.valid = common
        view.A = np.where(common,model.A,np.nan)
        shared.append(view)
    print(f"Shared hillslopes {common.sum()*base.ha:.4f} ha | {meta['model']} · {meta['objective']}")
    return SimpleNamespace(models=shared,months=months,metadata=meta,valid=common,ha=base.ha)


def compare(pair,transition,plan):
    masks = [land.allocate(m,plan['place'],plan['area'],plan['east'],plan['south'])[0]
             for m in pair.models]
    assert masks[0].sum()==masks[1].sum()
    codes = np.where(pair.valid,masks[0].astype(int)+2*masks[1].astype(int),np.nan)
    tables,rows,changes = [],[],{}
    for label,model,month in zip(LABELS,pair.models,pair.months):
        table = transition(plan['use'],plan['start'],plan['duration'],plan['ground'],month)
        tables.append(table)
        old = np.average(table.C,weights=table.R0)
        new = np.average(table.C_new,weights=table.R0)
        mass = np.nansum(model.A)*pair.ha
        for location,mask in zip(LABELS,masks):
            avoided = np.where(mask,model.A*(1-new/old),0.)
            changes[label,location] = np.where(pair.valid,avoided,np.nan)
            benefit = avoided.sum()*pair.ha
            rows.append(dict(model=label,plan=location,treated_ha=mask.sum()*pair.ha,
                             C=old,new_C=new,baseline_t_yr=mass,scenario_t_yr=mass-benefit,
                             avoided_t_yr=benefit,reduction_pct=100*benefit/mass))
    return SimpleNamespace(table=pd.DataFrame(rows).set_index(['model','plan']),months=tables,
                           masks=masks,codes=codes,changes=changes,plan=plan.copy())


def studio(pair,transition,controls):
    if pair is None:
        print('Comparison off. Continue with the core proposal.')
        return
    def draw(**plan):
        result = compare(pair,transition,plan)
        both = (result.codes==3).sum()
        count = result.masks[0].sum()
        print(f'{count*pair.ha:.3f} ha per plan | {both*pair.ha:.3f} ha shared | '
              f'{(count-both)*pair.ha:.3f} ha to relocate')
        fig,(a,b) = plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
        colors = ['#dfe5e7','#275f86','#b65727','#246852']
        a.imshow(result.codes,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(5)-.5,4),
                 interpolation='nearest')
        a.set_axis_off()
        a.set_title('Which cells would each model treat?')
        a.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,climate.CLASSES)],
                 loc='upper center',bbox_to_anchor=(.5,0),ncol=2,fontsize=8)
        x = np.arange(2)
        for i,name in enumerate(LABELS):
            values = result.table.loc[name,'avoided_t_yr'].reindex(LABELS)
            bars = b.bar(x+(i-.5)*.37,values,.37,color=colors[i+1],label=name+' estimate')
            b.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
        b.axhline(0,color='#304455',lw=.8)
        b.set(xticks=x,xticklabels=['Reference plan','Calibrated plan'],
              ylabel='Avoided gross loss (t/yr)',title='Same two plans, two estimates')
        b.margins(y=.22)
        b.legend(loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=8,ncol=2)
        plt.show()
        plt.close(fig)
        display(result.table.round(3))
    out = w.interactive_output(draw,controls)
    items = list(controls.values())
    display(w.VBox([w.HBox(items[i:i+2]) for i in range(0,len(items),2)]+[out]))


def save(destination,pair,result):
    folder = destination/'paired_models'
    folder.mkdir()
    ref = pair.models[0]
    result.table.to_csv(folder/'comparison.csv')
    pd.concat(result.months,keys=LABELS,names=['model','month']).to_csv(folder/'monthly.csv')
    pd.DataFrame([pair.metadata]).to_csv(folder/'calibration.csv',index=False)
    settings = []
    for label,model in zip(LABELS,pair.models):
        settings.append(dict(model=label,source=model.source,R=model.R,C=model.C,P=model.P,
                             area_ha=pair.valid.sum()*pair.ha,**result.plan))
        write_layer(folder/(label.lower()+'_baseline.tif'),model.grid,model.A,model.site,'t/ha/yr')
    pd.DataFrame(settings).to_csv(folder/'settings.csv',index=False)
    write_layer(folder/'allocation.tif',ref.grid,result.codes,ref.site,'0 neither, 1 reference, 2 calibrated, 3 both')
    for (model,plan),layer in result.changes.items():
        name = f'{model.lower()}_on_{plan.lower()}.tif'
        write_layer(folder/name,ref.grid,layer,ref.site,'t/ha/yr')
