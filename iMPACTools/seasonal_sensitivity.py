"""Spatial weights and paired SAFE experiments for iMPACT-Explore 9."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display
from safepython import PAWN
from . import mitigation as prior
from .catchment_maps import read_aligned_maps, cell_area_ha
from .scenario_baseline import _check_units

PLANS = ['Untreated'] + prior.NAMES
PERIODS = ['Winter','Spring','Summer','Autumn','Annual']
FACTORS = ['R winter','R spring','R summer','R autumn','K','Cover','Strips']
SEASON = np.array([0,0,1,1,1,2,2,2,3,3,3,0])


def choose(root):
    options = [('Montefrío · rebuild the €1,200 example',None)]
    for kind in ['Mitigation','Combined']:
        folders = (root/'iMPACT-Explore'/'results').glob('Montefrio_'+kind+'_*')
        options.extend((p.name,p) for p in sorted(folders,reverse=True) if p.is_dir())
    menu = w.Dropdown(options=options,description='Source',layout=w.Layout(width='95%'))
    display(menu)
    return menu


def load(root, folder):
    archived = folder is not None and folder.name.startswith('Montefrio_Mitigation_')
    if archived:
        meta = pd.read_csv(folder/'summary.csv')
        if len(meta)!=1 or meta.site.iloc[0]!='Montefrio':
            raise ValueError('Select one Montefrío mitigation run.')
        row = meta.iloc[0]
        files = ['climate']+[n.lower()+suffix for n in prior.NAMES for suffix in ('','_mask')]
        _check_units(folder,{f+'.tif':('0 or 1' if f.endswith('_mask') else 't/ha/yr') for f in files},'Montefrio')
        layers,grid = read_aligned_maps(folder,{f:f+'.tif' for f in files})
        A = layers['climate']
        valid = np.isfinite(A)
        ha = cell_area_ha(grid)
        if not (all(np.array_equal(np.isfinite(v),valid) for v in layers.values())
                and np.isclose(ha,row.cell_ha) and np.isclose(valid.sum()*ha,row.area_ha)):
            raise ValueError('Check the Explore 8 footprint and cell area.')
        m = pd.read_csv(folder/'monthly.csv',index_col='month')
        if len(m)!=12 or not m.index.is_unique:
            raise ValueError('Twelve distinct months are required.')
        m = m.reindex(prior.MONTHS)
        plans = pd.read_csv(folder/'strategies.csv',index_col='strategy')
        P,target = row.P,row.target_p
        masks = {}
        for name in prior.NAMES:
            values = layers[name.lower()+'_mask']
            if not np.isin(values[valid],[0,1]).all():
                raise ValueError('Invalid treatment mask.')
            masks[name] = values==1
    else:
        base,m = prior.load(root,folder)
        grid, valid = base.grid, base.valid
        A,ha,P,target = base.A,base.ha,base.P,prior.PRACTICES['Contour strips']
        m = m.assign(C_cover=m.C*np.where(np.isin(np.arange(1,13),[3,4,5,6]),1-.9*.75,1.))
        cells,_ = prior.ranked_cells(base,'Highest loss',50,50)
        masks = {}
        for name,cost in zip(prior.NAMES,[200,400,600]):
            masks[name] = np.zeros_like(base.valid)
            n = int(np.floor((1200+1e-9)/(cost*ha)))
            masks[name].flat[cells[:n]] = True
    calendar = m.copy()
    m = m[['R_trial','C','C_cover']].copy()
    total = np.nansum(A)*ha
    exposure = m.R_trial @ m.C
    if not (np.isfinite(m.values).all() and (m.values>=0).all() and (m.C_cover<=m.C).all()
            and (m.C<=1).all() and 0<P<=1 and 0<target<=1 and exposure>0 and total>0 and np.nanmin(A)>=0):
        raise ValueError('Check rates and monthly factors.')
    strip = min(P,target)/P
    cover = (m.R_trial @ m.C_cover)/exposure
    rows = [('Untreated',0.,0.,total)]
    for name in prior.NAMES:
        mask = masks[name]
        ratio = (cover if name!='Strips' else 1.)*(strip if name!='Cover' else 1.)
        rates = np.where(mask,A*ratio,A)
        mass = np.nansum(rates)*ha
        if archived and not (np.allclose(rates,layers[name.lower()],rtol=1e-5,equal_nan=True)
                             and np.isclose(mass,plans.loc[name,'remaining'],rtol=1e-5)
                             and np.isclose(mask.sum()*ha,plans.loc[name,'treated_ha'])):
            raise ValueError('The saved plan does not match its mask and factors.')
        rows.append((name,mask.sum()*ha,A[mask].sum()*ha/total,mass))
    summary = pd.DataFrame(rows,columns=['Plan','ha','share','nominal_t_yr']).set_index('Plan')
    return SimpleNamespace(total=total,months=m,strip_ratio=strip,summary=summary,
                           calendar=calendar, masks=masks, grid=grid, valid=valid, P=P,
                           site='Montefrio', folder=folder,
                           source=folder.name if folder else 'Explore 8 default')


def scores(X, y, seed, repeats=20, factors=FACTORS, bins=8):
    if np.ptp(y)==0:
        return pd.DataFrame(np.nan,index=factors+['Dummy'],columns=['p05','PAWN','p95'])
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        median,_,_,dummy = PAWN.pawn_indices(X,y,bins,Nboot=repeats,dummy=True)
    finally:
        np.random.set_state(state)
    bounds = np.percentile(np.column_stack([median,dummy]),[5,50,95],axis=0).T
    return pd.DataFrame(bounds,index=factors+['Dummy'],columns=['p05','PAWN','p95'])


def evaluate(X, runs, seed, plan=None):
    results = {}
    for name in PLANS:
        for period in PERIODS:
            if plan is None or name==plan or period=='Annual':
                results[name,period] = scores(X,runs[name][period].to_numpy(),seed)
    return pd.concat(results,names=['plan','period','factor'])


def figure(results, plan):
    matrix = results.PAWN.unstack('factor').reindex(columns=FACTORS+['Dummy'])
    groups = [matrix.loc[plan].reindex(PERIODS),matrix.xs('Annual',level='period').reindex(PLANS)]
    fig,axes = plt.subplots(1,2,figsize=(12,3.8),layout='constrained')
    top = max(.5,np.nanmax(matrix.values))
    for ax,group,title in zip(axes,groups,[plan+' · across seasons','Annual · across plans']):
        im = ax.imshow(group.values,vmin=0,vmax=top,cmap='YlGnBu',aspect='auto')
        ax.set(yticks=np.arange(len(group)),yticklabels=group.index,xticks=np.arange(8),
               xticklabels=['R win','R spr','R sum','R aut','K','Cover','Strips','Dummy'])
        ax.tick_params(axis='x',rotation=40)
        ax.set_title(title,color='#203e55',fontweight='bold')
        for (i,j),v in np.ndenumerate(group.values):
            ax.text(j,i,'–' if np.isnan(v) else f'{v:.2f}',ha='center',va='center',
                    color='white' if v>.52*top else '#122e40',fontsize=9)
    fig.colorbar(im,ax=axes,label='PAWN · median KS distance',shrink=.86)
    return fig


def studio(experiment):
    def slider(name,value,low,high):
        return w.IntSlider(description=name,min=low,max=high,step=5,value=value,
                           continuous_update=False,style={'description_width':'initial'})
    opts = dict(plan=w.Dropdown(description='Plan',options=PLANS,value='Both'),
                draws=w.Dropdown(description='Draws',options=[400,1000,2000,3000],value=1000),
                rain=slider('R ± (%)',25,5,60), delivery=slider('Minimum effect (%)',40,0,95),
                soil=slider('K ± (%)',15,5,40),seed=w.Dropdown(description='Seed',options=[7,42,91],value=42))
    def update(plan,**settings):
        X,runs = experiment(**settings)
        result = evaluate(X,runs,settings['seed'],plan)
        fig = figure(result,plan)
        plt.show()
        plt.close(fig)
        print('Median contribution in tonnes per year')
        display(runs[plan].median().round(1).to_frame().T)
    out = w.interactive_output(update,opts)
    items = list(opts.values())
    display(w.VBox([w.HBox(items[i:i+2]) for i in range(0,len(items),2)]+[out]))
    return opts


def export(root,data,settings,X,runs,results,stability,avoided,process=None):
    button = w.Button(description='Save analysis',icon='save')
    out = w.Output()
    @out.capture(clear_output=True)
    def save(_):
        path = root/'iMPACT-Explore'/'results'/pd.Timestamp.now().strftime('Montefrio_Seasonal_%Y%m%d_%H%M%S_%f')
        path.mkdir(parents=True)
        pd.DataFrame([dict(source=data.source,strip_ratio=data.strip_ratio,bins=8,repeats=20,
                                **settings)]).to_csv(path/'settings.csv',index=False)
        data.summary.to_csv(path/'plans.csv')
        data.months.to_csv(path/'monthly.csv',index_label='month')
        pd.DataFrame(X,columns=FACTORS).to_csv(path/'inputs.csv',index_label='draw')
        pd.concat(runs,names=['plan','draw']).to_csv(path/'losses.csv')
        results.to_csv(path/'indices.csv')
        avoided.to_csv(path/'avoided_indices.csv')
        stability.to_csv(path/'stability.csv',index=False)
        if process is not None:
            from . import seasonal_processes
            seasonal_processes.save(path, process)
        print('Saved in',path)
    button.on_click(save)
    display(button,out)
    return button
