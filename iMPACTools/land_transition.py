"""Spatial allocation and reusable displays for iMPACT-Explore 6."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import ipywidgets as w
from IPython.display import display
from . import climate_loss as climate
from .management import MONTHS, PRESETS
from .catchment_maps import read_aligned_maps, cell_area_ha, save_maps, write_layer
from .scenario_baseline import _check_units

PLACES = ['Highest loss', 'Lowest loss', 'Local patch']
USES = ['Extra cover', 'Pasture', 'Annual crop', 'Bare fallow', 'No change']


def choose(root):
    options = [('Montefrío · rebuild Explore 5 reference', None)]
    for kind in ['Climate','Baseline']:
        paths = (root/'iMPACT-Explore'/'results').glob('Montefrio_'+kind+'_*')
        options.extend((p.name,p) for p in sorted(paths,reverse=True) if p.is_dir())
    menu = w.Dropdown(options=options,description='Source',layout=w.Layout(width='95%'))
    display(menu)
    return menu


def load(root, folder):
    if folder is not None and folder.name.startswith('Montefrio_Climate_'):
        meta = pd.read_csv(folder/'summary.csv')
        if len(meta)!=1 or meta.site.iloc[0]!='Montefrio':
            raise ValueError('Select one Montefrio Explore 5 run.')
        row = meta.iloc[0]
        _check_units(folder,{'baseline.tif':'t/ha/yr'},'Montefrio')
        layers,grid = read_aligned_maps(folder, dict(A='baseline.tif'))
        A = layers['A']
        ha = cell_area_ha(grid)
        months = pd.read_csv(folder/'monthly.csv',index_col='month')
        if len(months)!=12 or not months.index.is_unique:
            raise ValueError('Expected twelve distinct calendar months.')
        months = months.reindex(MONTHS)
        if not (np.isclose(np.isfinite(A).sum()*ha,row.area_ha) and np.isclose(ha,row.cell_ha)
                and np.isclose(np.nansum(A)*ha,row.baseline_t_yr,rtol=1e-5)
                and np.isclose(months.R0.sum(),row.R) and np.isclose(months.R1.sum(),row.scenario_R)
                and np.allclose(months.R0*months.C,months.RC0)
                and np.allclose(months.R1*months.C,months.RC1)
                and np.isclose(months.RC0.sum(),row.R*row.C)):
            raise ValueError('Check the Explore 5 footprint, mass and monthly factors.')
        base = SimpleNamespace(A=A,grid=grid,ha=ha,valid=np.isfinite(A),source=folder.name,
                               site=row.site,P=row.P,C=row.C,R=row.R)
    else:
        base = climate.landscape(root,folder)
        weather = climate.climate(root,None)
        hist = weather['Reference','validation']
        trial = weather['Reference','scenario']
        shape = climate.calendar(None)
        C = shape*base.C/np.average(shape,weights=hist)
        if C.max()>1:
            C = base.C+(C-base.C)*(1-base.C)/(C.max()-base.C)
        months = pd.DataFrame(dict(R0=hist*base.R/hist.sum(), R1=trial*base.R/hist.sum(), C=C),
                              index=MONTHS)
    months = months[['R0','R1','C']].copy()
    if not (np.isfinite(months.values).all() and (months.values>=0).all()
            and months.C.between(0,1).all() and base.R>0 and base.C>0 and 0<base.P<=1
            and np.nansum(base.A)>0 and (base.A[base.valid]>=0).all()):
        raise ValueError('Check rainfall, soil loss and management factors.')
    return base,months


def ranked_cells(base, place, east, south):
    cells = np.flatnonzero(base.valid)
    rows,cols = np.unravel_index(cells,base.A.shape)
    x = cols.min()+east/100*np.ptp(cols)
    y = rows.min()+south/100*np.ptp(rows)
    if place=='Local patch':
        t = base.grid['transform']
        rank = ((cols-x)*t.a+(rows-y)*t.b)**2 + ((cols-x)*t.d+(rows-y)*t.e)**2
    else:
        rank = base.A.flat[cells] * (-1 if place=='Highest loss' else 1)
    return cells[np.argsort(rank,kind='stable')],(x,y)


def allocate(base, place, area, east, south):
    cells,(x,y) = ranked_cells(base,place,east,south)
    n = round(len(cells)*area/100)
    mask = np.zeros_like(base.valid)
    mask.flat[cells[:n]] = True
    return mask,(x,y)


def draw_zone(ax,base,mask,point=None):
    layer = np.where(base.valid,mask.astype(float),np.nan)
    ax.imshow(layer,cmap=ListedColormap(['#dce6e5','#09776c']),vmin=0,vmax=1,interpolation='nearest')
    if point is not None:
        ax.scatter(*point,marker='+',s=90,color='#a73f18',linewidth=2)
    ax.set_axis_off()


def overview(base, trials):
    fig,axes = plt.subplots(1,3,figsize=(11,3.55),layout='constrained')
    for ax,(name,(mask,point,table,A,stats)) in zip(axes,trials.items()):
        draw_zone(ax,base,mask,point if name=='Local patch' else None)
        ax.set_title(f"{name}   ·   {stats['reduction_pct']:.1f}% less",fontsize=11)
        ax.text(.5,-.02,f"{stats['avoided_t_yr']:.1f} t/yr avoided",ha='center',transform=ax.transAxes)
    fig.suptitle(f"Montefrío   ·   {stats['treated_ha']:.2f} ha in green   |   Same cover, different locations",
                 color='#203e55',fontweight='bold')
    return fig


def studio(base, simulate):
    def slider(label,value,low=0,high=100,step=5):
        return w.IntSlider(description=label,min=low,max=high,step=step,value=value,
                           continuous_update=False,style={'description_width':'initial'})
    controls = dict(place=w.Dropdown(description='Location',options=PLACES),
                    area=slider('Area (%)',20), east=slider('West → East',50),
                    south=slider('North → South',50), use=w.Dropdown(description='Change',options=USES),
                    start=w.Dropdown(description='Start',options=list(zip(MONTHS,range(1,13))),value=3),
                    duration=slider('Months',4,0,12,1),ground=slider('Extra cover (%)',75))
    def update(**params):
        local = params['place']=='Local patch'
        for key in ['east','south']:
            controls[key].disabled = not local
        for key in ['start','duration','ground']:
            controls[key].disabled = params['use']!='Extra cover'
        mask,point,table,A,stats = simulate(**params)
        fig,(a,b) = plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
        draw_zone(a,base,mask,point if local else None)
        a.set_title(f"Green · {stats['treated_ha']:.3f} ha selected")
        x = np.arange(12)
        b.bar(x-.2,table.R0*table.C,.4,color='#b76b39',label='Before')
        b.bar(x+.2,table.R0*table.C_new,.4,color='#09776c',label='After')
        b.set(xticks=x,xticklabels=MONTHS,ylabel='Monthly R × soil loss ratio',title='Inside the selection')
        b.tick_params(axis='x',rotation=40)
        b.spines[['top','right']].set_visible(False)
        b.legend(frameon=False)
        plt.show()
        plt.close(fig)
        print(f"Selected share of original loss {stats['share_pct']:.1f}%   |   "
              f"Local C {base.C:.4f} → {stats['new_C']:.4f}")
        print(f"Total {stats['baseline_t_yr']:.1f} → {stats['scenario_t_yr']:.1f} t/yr   |   "
              f"Reduction {stats['reduction_pct']:+.1f}%")
    out = w.interactive_output(update,controls)
    items = list(controls.values())
    display(w.VBox([w.HBox(items[i:i+2]) for i in range(0,len(items),2)]+[out]))
    return controls


def save(path,base,plan,trial,comparison):
    mask,_,table,A,stats = trial
    record = dict(site=base.site,source=base.source,cell_ha=base.ha,area_ha=base.valid.sum()*base.ha,
                  R=base.R,C=base.C,P=base.P,**plan,**stats)
    save_maps(path,base.grid,dict(baseline=base.A,transition=A,avoided=base.A-A),record,'t/ha/yr')
    write_layer(path/'selected.tif',base.grid,np.where(base.valid,mask.astype(float),np.nan),base.site,'0 or 1')
    C = np.where(mask,stats['new_C'],base.C)
    write_layer(path/'C.tif',base.grid,np.where(base.valid,C,np.nan),base.site,'dimensionless')
    table.to_csv(path/'monthly.csv',index_label='month')
    comparison.to_csv(path/'locations.csv',index_label='place')
