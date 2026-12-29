"""Inputs, budget plots and exports for iMPACT-Explore 8."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display
from . import combined_impacts as previous
from .land_transition import ranked_cells, draw_zone
from .management import MONTHS, PRACTICES
from .catchment_maps import read_aligned_maps, cell_area_ha, save_maps, write_layer
from .scenario_baseline import _check_units

NAMES = ['Cover','Strips','Both']
COLORS = ['#087564','#bc5529','#584887']


def choose(root):
    options = [('Montefrío · rebuild the Explore 7 example',None)]
    for p in sorted((root/'iMPACT-Explore'/'results').glob('Montefrio_Combined_*'),reverse=True):
        if p.is_dir():
            options.append((p.name,p))
    menu = w.Dropdown(options=options,description='Source',layout=w.Layout(width='95%'))
    display(menu)
    return menu


def load(root, folder):
    if folder is None:
        base,mask,m,_ = previous.load(root,None)
        m = m.assign(R_trial=m.R1,C_trial=m.C_new)
        B = base.A
        F = B*((m.R_trial @ m.C)/(m.R0 @ m.C))
        J = np.where(mask,B*((m.R_trial @ m.C_trial)/(m.R0 @ m.C)),F)
        grid,ha,P,source = base.grid,base.ha,base.P,'Explore 7 default'
    else:
        meta = pd.read_csv(folder/'summary.csv')
        if len(meta)!=1 or meta.site.iloc[0]!='Montefrio':
            raise ValueError('Select one Montefrío comparison.')
        row = meta.iloc[0]
        files = {key:key+'.tif' for key in ['baseline','climate','combined','selected']}
        _check_units(folder,{f:('0 or 1' if k=='selected' else 't/ha/yr')
                             for k,f in files.items()},'Montefrio')
        layers,grid = read_aligned_maps(folder,files)
        B,F,J,selected = (layers[k] for k in files)
        valid = np.isfinite(B)
        mask = selected==1
        ha,P,source = cell_area_ha(grid),row.P,folder.name
        m = pd.read_csv(folder/'monthly.csv',index_col='month')
        if len(m)!=12 or not m.index.is_unique:
            raise ValueError('Expected twelve months.')
        m = m.reindex(MONTHS)
        totals = pd.read_csv(folder/'comparison.csv',index_col='case')['t/yr']
        if not (all(np.array_equal(np.isfinite(v),valid) for v in layers.values())
                and np.isin(selected[valid],[0,1]).all() and np.isclose(ha,row.cell_ha)
                and np.isclose(valid.sum()*ha,row.area_ha) and np.isclose(mask.sum()*ha,row.selected_ha)
                and np.isclose(m.R0.sum(),row.R) and np.isclose(m.R0 @ m.C,row.R*row.C)
                and np.allclose([np.nansum(x)*ha for x in (B,F,J)],
                                totals.loc[['Baseline','Climate','Combined']],rtol=1e-5)):
            raise ValueError('Check the Explore 7 footprint, factors and totals.')
    m = m[['R0','R_trial','C','C_trial']].copy()
    exposure = m.R0 @ m.C
    if not (np.isfinite(m.values).all() and (m.values>=0).all() and exposure>0 and 0<P<=1
            and (m[['C','C_trial']]<=1).all().all() and np.nansum(F)>0 and np.nanmin(B)>=0
            and np.allclose(F,B*((m.R_trial @ m.C)/exposure),rtol=1e-5,equal_nan=True)
            and np.allclose(J,np.where(mask,B*((m.R_trial @ m.C_trial)/exposure),F),
                            rtol=1e-5,equal_nan=True)):
        raise ValueError('The monthly calendars must reproduce the archived maps.')
    return SimpleNamespace(A=F,baseline=B,combined=J,valid=np.isfinite(F),P=P,grid=grid,
                           ha=ha,source=source,site='Montefrio'),m


def figure(base,result,budget,focus):
    table,masks,curves,point = result
    fig,(a,b) = plt.subplots(1,2,figsize=(11,3.8),width_ratios=[1.25,1],layout='constrained')
    xmax = max(3000,1.25*budget)
    for name,color in zip(NAMES,COLORS):
        cost,benefit = curves[name]
        a.step(cost,benefit,where='post',color=color,lw=2,label=name)
        a.scatter(table.loc[name,'spent'],table.loc[name,'avoided'],color=color,s=44,zorder=4)
    a.axvline(budget,ls=':',color='#34495e')
    a.set(xlim=(0,xmax),xlabel='Annual spending (€)',ylabel='Avoided gross loss (t/yr)')
    a.set_ylim(0,max(1,max(v[x<=xmax].max() for x,v in curves.values())*1.35))
    a.spines[['right','top']].set_visible(False)
    a.legend(loc='upper left',ncol=3,frameon=False)
    draw_zone(b,base,masks[focus],point)
    b.set_title(f"{focus}  ·  {table.loc[focus,'treated_ha']:.2f} ha in green")
    fig.suptitle(f'Montefrío   |   How much soil loss can €{budget:,.0f} per year prevent?',
                 color='#203e55',fontweight='bold')
    return fig


def studio(base,compare):
    def slider(name,value,lo,hi,step):
        return w.IntSlider(description=name,value=value,min=lo,max=hi,step=step,
                           continuous_update=False,style={'description_width':'initial'})
    opts = dict(budget=slider('Budget €/yr',1200,0,8000,100),
                place=w.Dropdown(description='Location',options=['Highest loss','Local patch']),
                cover_cost=slider('Cover €/ha/yr',200,50,800,25),
                strip_cost=slider('Strips €/ha/yr',400,50,1200,25),
                start=w.Dropdown(description='First month',options=list(zip(MONTHS,range(1,13))),value=3),
                ground=slider('Extra cover (%)',75,0,100,5),
                target_p=w.FloatSlider(description='Strip P',value=PRACTICES['Contour strips'],
                                       min=.05,max=1,step=.05,continuous_update=False),
                focus=w.Dropdown(description='Show map',options=NAMES,value='Strips'))
    def update(focus,**settings):
        result = compare(**settings)
        fig = figure(base,result,settings['budget'],focus)
        plt.show()
        plt.close(fig)
        display(result[0][['treated_ha','spent','unspent','avoided','euros_per_t','remaining']].round(2))
    out = w.interactive_output(update,opts)
    items = list(opts.values())
    display(w.VBox([w.HBox(items[i:i+2]) for i in range(0,len(items),2)]+[out]))
    return opts


def save(path,base,calendar,settings,table,masks,rates):
    record = dict(site=base.site,source=base.source,cell_ha=base.ha,area_ha=base.valid.sum()*base.ha,
                  P=base.P,months=4,**settings)
    layers = dict(historical=base.baseline,climate=base.A,previous=base.combined)
    for key in NAMES:
        layers[key.lower()] = rates[key]
        layers[key.lower()+'_avoided'] = base.A-rates[key]
    save_maps(path,base.grid,layers,record,'t/ha/yr')
    for key in NAMES:
        write_layer(path/(key.lower()+'_mask.tif'),base.grid,
                    np.where(base.valid,masks[key].astype(float),np.nan),base.site,'0 or 1')
    table.to_csv(path/'strategies.csv',index_label='strategy')
    calendar.to_csv(path/'monthly.csv',index_label='month')
