"""Paired water and tillage Monte Carlo experiments for Test 7."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import joint_monte_carlo as joint, sediment_budget, redistribution_history
from .catchment_maps import read_aligned_maps, write_layer
from .tillage_erosion import redistribution

LAWS = ['Linear', 'Quadratic']


def prepare(root, data):
    site = data.meta['site']
    net = sediment_budget.load(root, site, None)
    if np.any(data.mask & ~net.hills):
        raise ValueError('Start 10 source cells must be D8 hillslopes.')
    dem = read_aligned_maps(net.folder, dict(z='topo/dem_catchment.tif'))[0]['z']
    basis = np.stack([redistribution(dem, np.sqrt(net.ha*10000), 1., response=s) for s in LAWS])
    np.testing.assert_allclose(np.nansum(basis, axis=(1,2))*net.ha, 0, atol=1e-8)
    cores = redistribution_history.tracer_locations(net.folder, data.mask)
    cells = np.full(data.mask.shape, -1, dtype=int)
    cells[data.mask] = np.arange(data.mask.sum())
    points = [('Peak gross source', int(np.argmax(data.rates.mean(axis=0)))),
              ('Strongest tillage loss', int(np.argmax(basis[0][data.mask]))),
              ('Strongest tillage gain', int(np.argmin(basis[0][data.mask])))]
    points += [(f'{p.source} · ID {p.ID}', int(cells[p.row,p.col])) for p in cores.itertuples()]
    return SimpleNamespace(data=data, net=net, basis=basis[:, data.mask], points=points)


def route_draws(context, ratio, capacity):
    """Vectorise Start 11 over draws, keeping one D8 network in memory per model."""
    net, data = context.net, context.data
    shape = (net.inside.size, len(ratio))
    active = np.flatnonzero(data.mask)
    factor = np.where(net.hills, net.area**.7 * net.gradient/.10, np.inf).ravel()
    water = np.empty((8, len(ratio), len(active)), dtype=np.float32)
    outlet = np.empty((8, len(ratio)))
    for m, rates in enumerate(data.rates):
        supply = np.zeros(shape)
        supply[active] = rates[:, None] * (ratio * net.ha)
        incoming = np.zeros(shape)
        for i,j in zip(net.u, net.v):
            sent = np.minimum(incoming[i] + supply[i], factor[i] * capacity)
            incoming[j] += sent
            supply[i] = sent - incoming[i]
        delivery = incoming[net.outlet]
        np.testing.assert_allclose(supply.sum(axis=0), delivery, atol=1e-8)
        outlet[m] = .75 * delivery
        water[m] = (supply[active] / net.ha).T
    return water, outlet


def sample_inputs(context, n=128, seed=42, water_pct=100, tillage_pct=100, passes=2):
    # Reuse the uniform Start 10 multiplier design and pair independent extra inputs.
    sim = joint.simulate(context.data, n=n, seed=seed, **dict(zip(
        ['R','K_scale','LS_scale','C','P'], np.array([20,15,10,50,20])*water_pct/100)))
    draws = sim.draws.copy()
    u = np.random.default_rng(seed).uniform(-1, 1, (n,4))
    draws['TC0'] = 20 + 10*u[:,0]*water_pct/100
    for j,(key,mid,width) in enumerate([('depth',.15,.05),('density',1.5,.15),('travel',1.,.4)],1):
        draws[key] = mid + width*u[:,j]*tillage_pct/100
    draws['k'] = draws.depth * draws.density * draws.travel * passes
    return draws


def simulate(context, n=128, seed=42, water_pct=100, tillage_pct=100, passes=2):
    draws = sample_inputs(context, n, seed, water_pct, tillage_pct, passes)
    water, outlet = route_draws(context, draws.ratio.to_numpy(), draws.TC0.to_numpy())
    return SimpleNamespace(draws=draws, water=water, outlet=outlet, settings=dict(
        n=n,seed=seed,water_pct=water_pct,tillage_pct=tillage_pct,passes=passes))


def at_cell(context, sim, idx):
    water = sim.water[:,:,idx].astype(float)
    till = context.basis[:,idx,None] * sim.draws.k.to_numpy()
    combined = (water[:,None,:]+till[None,:,:]).reshape(16,-1)
    return dict(Water=water, Tillage=till, Combined=combined)


def maps(context, sim, threshold):
    above = np.zeros((8,2,context.data.mask.sum()))
    gain = np.zeros_like(above)
    for t, basis in enumerate(context.basis):
        till = sim.draws.k.to_numpy()[:,None] * basis
        for m, water in enumerate(sim.water):
            total = water + till
            above[m,t] = 100*(total > threshold).mean(axis=0)
            gain[m,t] = 100*(total < 0).mean(axis=0)
    return dict(exceedance=above.mean(axis=(0,1)), deposition=gain.mean(axis=(0,1)),
                disagreement=np.ptp(above,axis=(0,1)))


def grid(data, values):
    layer = np.full(data.mask.shape, np.nan)
    layer[data.mask] = values
    return layer


def explore(context):
    data = context.data
    def slider(name, default, high, step=1):
        return w.IntSlider(description=name, value=default, min=0, max=high, step=step,
                           continuous_update=False)
    controls = dict(n=w.Dropdown(description='Draws', options=[64,128,256], value=128),
                    seed=slider('Seed',42,100), water_pct=slider('Water %',100,100,10),
                    tillage_pct=slider('Tillage %',100,100,10), passes=slider('Passes/yr',2,5),
                    threshold=slider('Threshold',20,200,5),
                    point=w.Dropdown(description='Location', options=[(s,i) for i,(s,_) in enumerate(context.points)]))
    state = dict(controls=controls)

    def update(point, threshold, **settings):
        state.pop('record', None)
        if 'sim' not in state or state['sim'].settings != settings:
            state['sim'] = simulate(context, **settings)
            state.pop('risk', None)
        sim = state['sim']
        if 'risk' not in state or state['threshold'] != threshold:
            state['risk'] = maps(context, sim, threshold)
            state['threshold'] = threshold
        label, idx = context.points[point]
        r,c = np.unravel_index(np.flatnonzero(data.mask)[idx], data.mask.shape)
        local = at_cell(context, sim, idx)
        rows = []
        for name, y in local.items():
            parts = joint.variance_parts(y)
            rows.append([name,*np.percentile(y,[5,50,95]),100*(y<0).mean(),100*(y>threshold).mean(),*parts])
        summary = pd.DataFrame(rows,columns=['Process','P05','Median','P95','Gain %','Above %',
                                             'Structure','Parameters','Interaction']).set_index('Process')
        print(f'{label} · row {r}, column {c} | {threshold} t/ha/yr threshold')
        display(summary.round(3))
        fig, axes = plt.subplots(2,2, figsize=(10,7), layout='constrained')
        for ax,(key,title) in zip(axes.flat, [('exceedance','Net loss above threshold (%)'),
                                              ('deposition','Net gain (%)'),
                                              ('disagreement','Exceedance range (percentage points)')]):
            im = ax.imshow(grid(data,state['risk'][key]), vmin=0,vmax=100, cmap='viridis',
                           interpolation='nearest')
            ax.scatter(c,r,s=95,facecolors='none',edgecolors='white',linewidths=2)
            ax.set_title(title)
            ax.set_axis_off()
            fig.colorbar(im,ax=ax,shrink=.8)
        ax = axes[1,1]
        conditional = (local['Combined']>threshold).mean(axis=1).reshape(8,2)*100
        for t,law in enumerate(LAWS):
            ax.bar(np.arange(8)+.35*t, conditional[:,t], width=.35, label=law,
                   color=['#147978','#d67a32'][t])
        ax.set(xticks=np.arange(8)+.175,xticklabels=joint.MODELS,ylim=(0,125),
               yticks=[0,25,50,75,100],ylabel='Above (%)',title='Selected cell · 16 combinations')
        ax.legend(ncol=2,fontsize=8)
        plt.show()
        plt.close(fig)
        p = (local['Combined']>threshold).mean(axis=0)
        print(f'Paired Monte Carlo SE {100*p.std(ddof=1)/np.sqrt(len(p)):.2f} percentage points')
        print('Outlet sediment yield P05, median, P95 (t/yr):', np.percentile(sim.outlet,[5,50,95]).round(2))
        state.update(summary=summary,local=local,record=dict(settings,threshold=threshold,
                     location=label,row=r,col=c,storage_pct=25))
    out = w.interactive_output(update,controls)
    lines = [w.HBox([controls[a],controls[b]]) for a,b in
             [('n','seed'),('water_pct','tillage_pct'),('passes','threshold')]]
    display(w.VBox([*lines,controls['point'],out]))
    return state


def save(destination, context, state):
    if 'record' not in state:
        raise ValueError('Run the process panel before saving.')
    data = context.data
    destination.mkdir(parents=True,exist_ok=False)
    pd.DataFrame([{**data.meta, **state['record']}]).to_csv(destination/'settings.csv',index=False)
    frame = state['sim'].draws.copy()
    for process, labels, rates in [('water', joint.MODELS, state['local']['Water']),
                                   ('tillage', LAWS, state['local']['Tillage']),
                                   ('combined', [m+'_'+t for m in joint.MODELS for t in LAWS], state['local']['Combined']),
                                   ('outlet', joint.MODELS, state['sim'].outlet)]:
        for label, values in zip(labels,rates):
            frame[process+'_'+label] = values
    frame.to_csv(destination/'draws.csv',index_label='draw')
    state['summary'].to_csv(destination/'components.csv')
    data.table.to_csv(destination/'formulations.csv', index_label='model')
    for key, values in state['risk'].items():
        write_layer(destination/(key+'.tif'),data.grid,grid(data,values),data.meta['site'],
                    'percentage points' if key=='disagreement' else 'percent')
