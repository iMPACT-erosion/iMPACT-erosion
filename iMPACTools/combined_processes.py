"""Paired water and tillage cases for Explore 7, with one common treatment footprint."""
from copy import copy
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import combined_impacts as core, joint_monte_carlo as joint, sediment_budget
from .catchment_maps import load_rusle_maps, read_aligned_maps, write_layer
from .scenario_baseline import _check_units
from .tillage_erosion import redistribution

LAWS = ['Linear','Quadratic']
NAMES = [m+' · '+law for m in joint.MODELS for law in LAWS]


def selectors(root,source):
    locations = [('Original selection','Original')]
    if source is not None and (source/'paired_models'/'allocation.tif').is_file():
        locations.extend([('Explore 6 · '+s+' plan',s) for s in ('Reference','Calibrated')])
    location = w.Dropdown(description='Footprint',options=locations,layout=w.Layout(width='420px'))
    display(location)
    return location,joint.choose(root,'Montefrio')


def prepare(root,source,base,mask,calendar,plan,location,ensemble_path):
    site = base.site
    folder = root/'Case_studies'/site
    net = sediment_budget.load(root,site,None)
    ensemble = joint.load(root,site,load_rusle_maps(folder),ensemble_path)
    files = {'dem':'topo/dem_catchment.tif'}
    if location != 'Original':
        directory = source/'paired_models'
        _check_units(directory,{'allocation.tif':'0 neither, 1 reference, 2 calibrated, 3 both'},site)
        files['zones'] = (directory/'allocation.tif').resolve()
    layers,grid = read_aligned_maps(folder,files)
    if any(grid[key]!=base.grid[key] for key in ('crs','transform','height','width')):
        raise ValueError('The Explore 6 baseline must align with the orchard DEM.')
    valid = base.valid & ensemble.mask & net.hills
    if location != 'Original':
        codes = layers['zones']
        valid &= np.isfinite(codes)
        if not np.isin(codes[valid],[0,1,2,3]).all():
            raise ValueError('Invalid Explore 6 allocation codes.')
        mask = np.isin(codes,[1 if location=='Reference' else 2,3])
    if not valid.any():
        raise ValueError('The input maps have no shared hillslopes.')
    selected = valid & mask
    print(f'Common area {valid.sum()*net.ha:.4f} ha | Treated {selected.sum()*net.ha:.4f} ha '
          f'| Outside overlap {(mask & ~valid).sum()*net.ha:.4f} treated ha')
    # Preserve each equation's R, K and LS. Apply the same monthly climate ratios, C and P.
    factors = []
    for rain,cover in [('R0','C'),('R_trial','C'),('R0','C_trial'),('R_trial','C_trial')]:
        local = calendar[rain] @ calendar[cover]
        other = calendar[rain] @ calendar.C
        factors.append(np.where(selected[valid],local,other)/(calendar.R0@calendar.C))
    factors = np.stack(factors)
    scale = base.C*base.P/(ensemble.meta['C']*ensemble.meta['P'])
    sources = ensemble.rates[:,valid[ensemble.mask]]*scale
    sources = np.vstack([base.A[valid],sources])
    gross = sources[:,None,:]*factors[None,:,:]
    water = np.empty_like(gross)
    ledger = []
    network = copy(net)
    network.active = valid
    network.gross = np.full(valid.shape,np.nan)
    for m,name in enumerate(['Core',*joint.MODELS]):
        for j,case in enumerate(core.CASES):
            network.gross[valid] = gross[m,j]
            run = sediment_budget.route(network,capacity=20.,retention=25)
            water[m,j] = run.net[valid]
            ledger.append(dict(model=name,case=case,**run.summary))
    info = dict(site=site,source=base.source,ensemble=ensemble.meta['ensemble'],
                footprint=location,common_ha=valid.sum()*net.ha,treated_ha=selected.sum()*net.ha,
                C=base.C,P=base.P,TC0=20,storage_pct=25,depth=.15,density=1.5,travel=1.,
                edge_rule='minimum neighbouring passes',**plan)
    return SimpleNamespace(valid=valid,selected=selected,dem=np.where(valid,layers['dem'],np.nan),
                           ha=net.ha,grid=grid,water=water,gross=gross,ledger=pd.DataFrame(ledger),
                           settings=info,formulations=ensemble.table.copy())


def compute(data,before,after):
    """Land interpolates cover and effort. Tillage is conservative on the common footprint."""
    fraction = data.settings['land']/100
    original = np.full(data.valid.shape,float(before))
    trial = np.where(data.selected,before+fraction*(after-before),before)
    till = np.empty((2,4,data.valid.sum()))
    for t,law in enumerate(LAWS):
        for j,passes in enumerate([original,trial]):
            k = .15*1.5*1.*passes
            rate = redistribution(data.dem,np.sqrt(data.ha*10000),k,response=law)[data.valid]
            np.testing.assert_allclose(rate.sum()*data.ha,0,atol=1e-8)
            till[t,2*j:2*j+2] = rate
    net = (data.water[1:,None]+till[None,:]).reshape(16,4,-1)
    core_net = data.water[0]+till[0]
    ledger = data.ledger.copy()
    rows = []
    for i,name in enumerate(['Core · Linear',*NAMES]):
        m = 0 if i==0 else (i-1)//2+1
        t = 0 if i==0 else (i-1)%2
        y = core_net if i==0 else net[i-1]
        for j,case in enumerate(core.CASES):
            row = ledger.iloc[m*4+j]
            rows.append(dict(model=name,case=case,gross_t_yr=row.gross,
                             deposited_t_yr=row.deposition,outlet_t_yr=row.yield_t_yr,
                             tillage_moved_t_yr=np.maximum(till[t,j],0).sum()*data.ha,
                             positive_net_t_yr=np.maximum(y[j],0).sum()*data.ha,
                             hotspot_ha=(y[j]>data.settings['threshold']).sum()*data.ha,
                             gain_ha=(y[j]<0).sum()*data.ha))
    summary = pd.DataFrame(rows).set_index(['model','case'])
    return SimpleNamespace(net=net,core_net=core_net,till=till,summary=summary,
                           before=before,after=after)


def layer(data,values):
    a = np.full(data.valid.shape,np.nan)
    a[data.valid] = values
    return a


def votes(result):
    # Positive means less local net loss under the combined plan than climate alone.
    return (result.net[:,1]-result.net[:,3]>1e-8).sum(axis=0)


def studio(data):
    before = w.IntSlider(description='Before',value=2,max=5,continuous_update=False)
    after = w.IntSlider(description='Proposed',value=1,max=5,continuous_update=False)
    model = w.Dropdown(description='Model',options=['Core · Linear',*NAMES])
    case = w.ToggleButtons(options=core.CASES,value='Combined')
    state = dict(before=before,after=after,model=model,case=case)

    def draw(old,new,name,scenario):
        if state.get('key') != (old,new):
            state['result'] = compute(data,old,new)
            state['key'] = (old,new)
        result = state['result']
        j = core.CASES.index(scenario)
        idx = [ 'Core · Linear',*NAMES].index(name)
        m,t = (0,0) if idx==0 else ((idx-1)//2+1,(idx-1)%2)
        y = result.core_net if idx==0 else result.net[idx-1]
        layers = [data.water[m,j],result.till[t,j],y[j]]
        limit = max(1,np.percentile(np.abs(layers),98))
        fig,axes = plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
        for ax,values,title in zip(axes,layers,['Net water','Tillage','Combined net loss']):
            im = ax.imshow(layer(data,values),cmap='RdBu_r',vmin=-limit,vmax=limit,interpolation='nearest')
            if data.selected.any() and not data.selected.all():
                ax.contour(data.selected.astype(float),levels=[.5],colors='#272d46',linewidths=.35)
            ax.set_title(title)
            ax.set_axis_off()
        fig.colorbar(im,ax=axes,label='t/ha/yr',shrink=.8,extend='both')
        plt.show()
        plt.close(fig)
        print(f"Effective passes inside the plan: {old+data.settings['land']/100*(new-old):.2f}"
              f" | Net hotspot threshold {data.settings['threshold']:g} t/ha/yr")
        display(result.summary.loc[name].round(3))
    out = w.interactive_output(draw,dict(old=before,new=after,name=model,scenario=case))
    display(w.VBox([w.HBox([before,after]),model,case,out]))
    return state


def compare(data,result):
    table = result.summary.loc[NAMES]
    changes = {}
    for key in ['positive_net_t_yr','hotspot_ha','outlet_t_yr']:
        values = table[key].unstack().reindex(NAMES)
        changes[key] = values.Climate-values.Combined
    frame = pd.DataFrame(changes)
    fig,(a,b) = plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    im = a.imshow(layer(data,votes(result)),cmap='viridis',vmin=0,vmax=16,interpolation='nearest')
    a.set_axis_off()
    a.set_title('Less net loss with the plan')
    fig.colorbar(im,ax=a,shrink=.75,ticks=[0,4,8,12,16],label='Formulations out of 16')
    for t,law in enumerate(LAWS):
        b.bar(np.arange(8)+(t-.5)*.37,frame.positive_net_t_yr.iloc[t::2],.37,
              label=law,color=['#217a76','#c87734'][t])
    b.axhline(0,color='black',lw=.8)
    b.set(xticks=range(8),xticklabels=joint.MODELS,ylabel='Climate − combined (t/yr)',
          title='Reduction in losses from net-eroding cells')
    b.legend(fontsize=8)
    plt.show()
    plt.close(fig)
    display(frame.round(3))
    return frame


def save(destination,data,result):
    folder = destination/'processes'
    folder.mkdir()
    pd.DataFrame([dict(data.settings,before=result.before,proposed=result.after)]).to_csv(
        folder/'settings.csv',index=False)
    data.formulations.to_csv(folder/'formulations.csv',index_label='model')
    result.summary.to_csv(folder/'cases.csv')
    data.ledger.to_csv(folder/'water_budget.csv',index=False)
    def write(name,values,units='t/ha/yr'):
        write_layer(folder/(name+'.tif'),data.grid,layer(data,values),data.settings['site'],units)
    write('selected',data.selected[data.valid].astype(float),'0 or 1')
    write('votes',votes(result),'count')
    for i,name in enumerate(['Core',*joint.MODELS]):
        write(name+'_water_change',data.water[i,1]-data.water[i,3])
    for t,law in enumerate(LAWS):
        write(law+'_tillage_change',result.till[t,1]-result.till[t,3])
    write('median_net_change',np.median(result.net[:,1]-result.net[:,3],axis=0))
