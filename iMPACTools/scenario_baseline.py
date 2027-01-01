"""Input audits and paired scenario experiments for iMPACT-Explore 2."""
from pathlib import Path
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from IPython.display import display

from .catchment_maps import (cell_area_ha, load_rusle_maps, read_aligned_maps,
                             save_maps, write_layer, RUSLE_FILES)


def source_choices(root):
    choices = []
    for site in ('Montefrio','SantaCruz'):
        folder = root/'Case_studies'/site
        if all((folder/f).is_file() for f in RUSLE_FILES.values()):
            choices.append((site+' · supplied example',folder))
    for section,pattern,required in [
            ('iMPACT-Start','*_RUSLE_*',['baseline.tif','summary.csv']),
            ('iMPACT-Explore','Synthetic_*',['LS.tif','basin.tif','summary.csv'])]:
        for path in sorted((root/section/'results').glob(pattern),reverse=True):
            if all((path/f).is_file() for f in required):
                choices.append((section+' · '+path.name,path))
    if not choices:
        raise FileNotFoundError('Restore the case study folders or save a Start 10 or Explore 1 run.')
    return choices


def sources(root):
    menu = w.Dropdown(options=source_choices(root),description='Source',layout=w.Layout(width='95%'))
    display(menu)
    return menu


def _check_units(folder, names, site):
    for filename,unit in names.items():
        with rasterio.open(folder/filename) as src:
            tags = src.tags()
            if tags.get('units') != unit or tags.get('case_study') != site:
                raise ValueError(f'Check units and case study tags in {filename}.')


def load_reference(root, folder):
    folder = Path(folder)
    source = str(folder.relative_to(root))
    area_record = None
    archived = None
    metadata = {}
    R,C,P = 700.,.20,1.
    if folder.parent.name == 'Case_studies':
        site = folder.name
        data = load_rusle_maps(folder)
        grid,K,LS,ha = data.grid,data.K,data.LS,data.cell_ha
        origin = 'Supplied IDW K and LS · illustrative R, C and P'
    else:
        summary = pd.read_csv(folder/'summary.csv')
        if len(summary)!=1:
            raise ValueError('Select one unmodified run summary.')
        metadata = summary.iloc[0].dropna().to_dict()
        site = metadata['site']
        if site == 'Synthetic' and folder.name.startswith('Synthetic_'):
            _check_units(folder,{'LS.tif':'dimensionless','basin.tif':'0 or 1'},site)
            layers,grid = read_aligned_maps(folder,dict(ls='LS.tif',mask='basin.tif'))
            dx = float(metadata['cell_m'])
            t = grid['transform']
            if not np.isfinite(dx) or dx<=0 or not np.allclose([t.a,t.b,t.d,t.e],[dx,0,0,-dx]):
                raise ValueError('Synthetic grid and recorded cell width disagree.')
            ha = dx**2/10000
            inside = layers['mask']==1
            if not np.isclose(inside.sum()*ha,metadata['area_ha']):
                raise ValueError('The selected gauge area has changed.')
            LS = np.where(inside,layers['ls'],np.nan)
            K = np.where(np.isfinite(LS),.03,np.nan)
            origin = 'Explore 1 · local metre grid · illustrative K = 0.03, R, C and P'
        else:
            if site not in ('Montefrio','SantaCruz') or not folder.name.startswith(site+'_RUSLE_'):
                raise ValueError('Check the site and directory of this Start 10 run.')
            R,C,P = (float(metadata[k]) for k in ('R','C','P'))
            area_record = metadata['area_ha']
            files = dict(archived='baseline.tif')
            units = {'baseline.tif':'t/ha/yr'}
            if (folder/'K.tif').exists() or (folder/'LS.tif').exists():
                files.update(K='K.tif',LS='LS.tif')
                units.update({'K.tif':'t ha h / (ha MJ mm)','LS.tif':'dimensionless'})
                origin = 'Start 10 · archived K and LS'
            else:
                origin = 'Legacy Start 10 · verified against supplied K and LS'
                base = root/'Case_studies'/site
                files.update({k:base/f for k,f in RUSLE_FILES.items()})
            _check_units(folder,units,site)
            layers,grid = read_aligned_maps(folder,files)
            ha = cell_area_ha(grid)
            archived = layers['archived']
            K,LS = layers['K'],layers['LS']
            if 'dem' in layers:
                valid = np.isfinite(layers['dem']) & np.isfinite(layers['hillslope'])
                K,LS = (np.where(valid,x,np.nan) for x in (K,LS))
    valid = np.isfinite(K) & np.isfinite(LS) & (K>=0) & (LS>=0)
    if not valid.any() or not (np.isfinite(R) and R>0 and 0<C<=1 and 0<P<=1):
        raise ValueError('Check the factor ranges and overlapping hillslopes.')
    K,LS = (np.where(valid,x,np.nan) for x in (K,LS))
    A = R*K*LS*C*P
    if not np.isfinite(A[valid]).all() or np.nansum(A)<=0:
        raise ValueError('A positive finite baseline is required.')
    if archived is not None:
        if not (np.allclose(A,archived,rtol=1e-5,atol=1e-8,equal_nan=True)
                and np.isclose(ha*valid.sum(),area_record)
                and np.isclose(ha*np.nansum(A),metadata['baseline_t_yr'],rtol=1e-5)):
            raise ValueError('Reference mismatch. Check the original maps or export again from Start 10.')
    print(origin)
    print(f'{site} | {valid.sum():,} hillslope cells | {ha:.4f} ha/cell | {valid.sum()*ha:.4f} ha')
    if archived is not None:
        print('Archived rates, valid cells, area and total reproduced.')
    return SimpleNamespace(site=site,source=source,origin=origin,metadata=metadata,grid=grid,
                           R=R,C=C,P=P,K=K,LS=LS,valid=valid,ha=ha,A=A)


def paired(reference, trial, ha):
    if reference.shape != trial.shape:
        raise ValueError('Compare aligned grids.')
    common = np.isfinite(reference)&np.isfinite(trial)
    if not common.any():
        raise ValueError('No common cells.')
    rows = []
    for label,values in [('Full baseline',reference),('Paired baseline',reference[common]),
                         ('Paired scenario',trial[common])]:
        v = values[np.isfinite(values)]
        rows.append((label,len(v),len(v)*ha,v.mean(),v.sum()*ha))
    return pd.DataFrame(rows,columns=['Footprint','Cells','Area_ha','Mean_t_ha_yr','Total_t_yr']).set_index('Footprint')


def compare_maps(base,trial):
    common = np.isfinite(trial)&np.isfinite(base)
    delta = np.where(common,trial-base,np.nan)
    top = max(np.nanpercentile(base,98),np.nanpercentile(trial,98),1.e-9)
    bound = max(float(np.nanmax(abs(delta))),1.e-8)
    fig,axes = plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,v,title in zip(axes[:2],[base,trial],['Full baseline','Scenario with gaps']):
        im = ax.imshow(v,cmap='YlOrRd',vmin=0,vmax=top,interpolation='nearest')
        ax.set_title(title,fontsize=11)
    fig.colorbar(im,ax=axes[:2],orientation='horizontal',extend='max',label='Loss (t/ha/yr)',shrink=.8)
    change = axes[2].imshow(delta,cmap=plt.get_cmap('RdBu_r').with_extremes(bad='#d1d6db'),
                            vmin=-bound,vmax=bound,interpolation='nearest')
    axes[2].set_title('Change on shared cells',fontsize=11)
    fig.colorbar(change,ax=axes[2],orientation='horizontal',label='Scenario − baseline (t/ha/yr)')
    for ax in axes:
        ax.axis('off')
    return fig


def scenario_lab(run, simulate):
    def slider(name,minimum,maximum,value):
        return w.IntSlider(description=name,min=minimum,max=maximum,value=value,step=5,
                           continuous_update=False,style={'description_width':'110px'})
    controls = dict(r_change=slider('R change (%)',-50,100,0),cut=slider('C cut (%)',0,90,0),
                    missing=slider('Missing (%)',0,40,10),
                    pattern=w.Dropdown(description='Remove',options=['Highest loss','Lowest loss','Random']))
    def update(**params):
        trial = simulate(**params)
        table = paired(run.A,trial,run.ha)
        full,base,after = table.Total_t_yr
        fig = compare_maps(run.A,trial)
        plt.show()
        plt.close(fig)
        display(table.round(4))
        print(f'Unmatched change {after/full-1:+.1%} | Paired change {after/base-1:+.1%}'
              if base>0 else 'No positive loss on shared cells.')
    out = w.interactive_output(update,controls)
    display(w.VBox([w.HBox([controls['r_change'],controls['cut']]),
                    w.HBox([controls['missing'],controls['pattern']]),out]))
    return controls


def save(destination,run,trial,settings):
    table = paired(run.A,trial,run.ha)
    record = dict(site=run.site,source=run.source,origin=run.origin,R=run.R,C=run.C,P=run.P,
                  cell_ha=run.ha,area_ha=table.Area_ha.iloc[0],baseline_t_yr=table.Total_t_yr.iloc[0],
                  paired_ha=table.Area_ha.iloc[1],seed=42,**settings)
    save_maps(destination,run.grid,dict(baseline=run.A,scenario=trial,change=trial-run.A),
              record,'t/ha/yr')
    for name,v,unit in [('K',run.K,'t ha h / (ha MJ mm)'),('LS',run.LS,'dimensionless'),
                        ('common',np.where(run.valid,np.isfinite(trial).astype(float),np.nan),'0 or 1')]:
        write_layer(destination/(name+'.tif'),run.grid,v,run.site,unit)
    table.to_csv(destination/'comparison.csv')
    pd.DataFrame([run.metadata or {'source':run.source}]).to_csv(destination/'source.csv',index=False)
