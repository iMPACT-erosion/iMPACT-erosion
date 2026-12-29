"""Crossed climate and management experiments for iMPACT-Explore 7."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import ipywidgets as w
from IPython.display import display
from . import land_transition as land
from .management import MONTHS
from .catchment_maps import read_aligned_maps, cell_area_ha, save_maps, write_layer
from .scenario_baseline import _check_units

CASES = ['Baseline','Climate','Land','Combined']
COLORS = ['#244762','#c36132','#107868','#654d87']


def choose(root):
    options = [('Montefrío · rebuild the Explore 6 example',None)]
    for kind in ['Transition','Climate']:
        folders = (root/'iMPACT-Explore'/'results').glob('Montefrio_'+kind+'_*')
        options.extend((p.name,p) for p in sorted(folders,reverse=True) if p.is_dir())
    menu = w.Dropdown(options=options,description='Source',layout=w.Layout(width='95%'))
    display(menu)
    return menu


def load(root, folder):
    if folder is None or folder.name.startswith('Montefrio_Climate_'):
        base,months = land.load(root,folder)
        mask,_ = land.allocate(base,'Highest loss',20,50,50)
        months['C_new'] = months.C.copy()
        months.loc[months.index[2:6],'C_new'] *= 1-.90*.75
        label = 'Extra cover · 75% · March–June · highest-loss 20%'
    else:
        meta = pd.read_csv(folder/'summary.csv')
        if len(meta)!=1 or meta.site.iloc[0]!='Montefrio':
            raise ValueError('Choose a single Montefrío transition.')
        row = meta.iloc[0]
        files = {k:k+'.tif' for k in ['baseline','selected','transition','C']}
        _check_units(folder,{'baseline.tif':'t/ha/yr','transition.tif':'t/ha/yr',
                             'selected.tif':'0 or 1','C.tif':'dimensionless'},'Montefrio')
        layers,grid = read_aligned_maps(folder,files)
        A = layers['baseline']
        valid = np.isfinite(A)
        ha = cell_area_ha(grid)
        if not (all(np.array_equal(np.isfinite(v),valid) for v in layers.values())
                and np.isin(layers['selected'][valid],[0,1]).all()
                and np.isclose(ha,row.cell_ha) and np.isclose(valid.sum()*ha,row.area_ha)
                and np.isclose(np.nansum(A)*ha,row.baseline_t_yr,rtol=1e-5)
                and (A[valid]>=0).all() and row.baseline_t_yr>0 and 0<row.P<=1):
            raise ValueError('Check the Explore 6 grid, mask, area and total.')
        mask = layers['selected']==1
        months = pd.read_csv(folder/'monthly.csv',index_col='month')
        if len(months)!=12 or not months.index.is_unique:
            raise ValueError('Twelve distinct months are required.')
        months = months.reindex(MONTHS)
        base = SimpleNamespace(A=A,valid=valid,grid=grid,ha=ha,site=row.site,source=folder.name,
                               R=row.R,C=row.C,P=row.P)
        label = f'{row.use} · {row.place} · {row.area:g}%'
    if not (np.isfinite(months.values).all() and (months[['R0','R1']]>=0).all().all()
            and months.R1.sum()>0 and base.R>0 and base.C>0 and np.isclose(months.R0.sum(),base.R)
            and months.C.between(0,1).all() and months.C_new.between(0,1).all()
            and np.isclose(months.R0 @ months.C,base.R*base.C)):
        raise ValueError('Check monthly erosivity, cover and baseline factors.')
    if folder is not None and folder.name.startswith('Montefrio_Transition_'):
        annual = np.where(mask,np.average(months.C_new,weights=months.R0),base.C)
        predicted = A*annual/base.C
        if not (np.isclose(mask.sum()*ha,row.treated_ha)
                and np.allclose(layers['C'][valid],annual[valid],rtol=1e-5)
                and np.allclose(predicted,layers['transition'],equal_nan=True,rtol=1e-5)
                and np.isclose(np.nansum(predicted)*ha,row.scenario_t_yr,rtol=1e-5)):
            raise ValueError('The historical transition does not reproduce Explore 6.')
    return base,mask,months,label


def totals(base,maps,threshold):
    rows = []
    for key in CASES:
        A = maps[key]
        rows.append([np.nansum(A)*base.ha,np.nanmean(A),(A>threshold).sum()*base.ha])
    return pd.DataFrame(rows,index=CASES,columns=['t/yr','t/ha/yr','Above (ha)'])


def figure(base,mask,maps,threshold):
    table = totals(base,maps,threshold)
    fig,(a,b) = plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    heights = table['t/yr']
    bars = a.bar(CASES,heights,color=COLORS,width=.65)
    a.bar_label(bars,fmt='%.1f',padding=4)
    a.axhline(heights.iloc[0],color=COLORS[0],lw=1,ls=':',zorder=0)
    a.set(title='Gross soil loss (t/yr)',ylim=(0,heights.max()*1.23),yticks=[])
    a.spines[['left','top','right']].set_visible(False)
    land.draw_zone(b,base,mask)
    b.set_title(f'Selected area  ·  {mask.sum()*base.ha:.2f} ha')
    fig.suptitle('Montefrío   |   Can the land use change offset the climate effect?',
                 fontweight='bold',color='#203e55')
    return fig


def hotspots(base,maps,threshold):
    old = base.A>threshold
    new = maps['Combined']>threshold
    return np.where(base.valid,old.astype(int)+2*new.astype(int),np.nan)


def hotspot_map(base,maps,threshold):
    codes = hotspots(base,maps,threshold)
    colors = ['#e1e9e9','#0b806f','#ed8035','#803846']
    labels = ['Neither','Baseline only','New','Both']
    fig,ax = plt.subplots(figsize=(7,3.6),layout='constrained')
    palette = ListedColormap(colors)
    ax.imshow(codes,cmap=palette,norm=BoundaryNorm(np.arange(5)-.5,4),interpolation='nearest')
    ax.set_axis_off()
    ax.set_title(f'Above {threshold:g} t/ha/yr  ·  baseline vs combined')
    ax.legend(handles=[Patch(facecolor=c,label=f'{label}  ·  {(codes==i).sum()*base.ha:.3f} ha')
                       for i,(c,label) in enumerate(zip(colors,labels))],
              loc='center left',bbox_to_anchor=(1,.5),frameon=False)
    return fig


def studio(base,mask,simulate):
    def slider(name,low,high,step,value):
        return w.IntSlider(description=name,min=low,max=high,step=step,value=value,
                           continuous_update=False,style={'description_width':'initial'})
    controls = dict(climate=slider('Climate (%)',0,100,5,100),land=slider('Land (%)',0,100,5,100),
                    shift=slider('Shift (months)',-6,6,1,0),threshold=slider('Threshold',1,200,1,100))
    def update(**params):
        maps,_ = simulate(**params)
        threshold = params['threshold']
        report = totals(base,maps,threshold)
        fig = figure(base,mask,maps,threshold)
        plt.show()
        plt.close(fig)
        fig = hotspot_map(base,maps,threshold)
        plt.show()
        plt.close(fig)
        b,c,l,j = report['t/yr']
        print(f'Net change {j-b:+.1f} t/yr   |   Interaction {j-c-l+b:+.1f} t/yr   |   '
              f'At or below baseline? {j<=b+1e-8}')
    out = w.interactive_output(update,controls)
    items = list(controls.values())
    display(w.VBox([w.HBox(items[:2]),w.HBox(items[2:]),out]))
    return controls


def save(path,base,mask,settings,maps,calendar,report,description):
    record = dict(site=base.site,source=base.source,transition=description,cell_ha=base.ha,
                  area_ha=base.valid.sum()*base.ha,selected_ha=mask.sum()*base.ha,
                  R=base.R,C=base.C,P=base.P,**settings)
    save_maps(path,base.grid,{key.lower():v for key,v in maps.items()},record,'t/ha/yr')
    write_layer(path/'selected.tif',base.grid,np.where(base.valid,mask.astype(float),np.nan),base.site,'0 or 1')
    write_layer(path/'hotspots.tif',base.grid,hotspots(base,maps,settings['threshold']),base.site,'0, 1, 2, 3')
    report.to_csv(path/'comparison.csv',index_label='case')
    calendar.to_csv(path/'monthly.csv',index_label='month')
