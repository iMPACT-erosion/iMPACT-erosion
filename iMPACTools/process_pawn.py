"""Paired SAFE-PAWN analysis of the Test 7 water and tillage experiment."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import ensemble_pawn as multi, joint_monte_carlo as joint, process_monte_carlo as proc
from .catchment_maps import export_button

INPUTS = multi.INPUTS + ['TC0', 'depth', 'density', 'travel']
FACTORS = multi.FACTORS + ['TC₀', 'Depth', 'Density', 'Travel']
MODELS = [m+'_'+law for m in joint.MODELS for law in proc.LAWS]
OUTPUTS = ['Net loss', 'Above threshold', 'Outlet yield']


def choose(root, site):
    options = []
    for section, kind, files in [('Test', 'ProcessMC', ['settings.csv','formulations.csv','draws.csv']),
                                 ('Start', 'Ensemble', ['settings.csv','models.csv'])]:
        for path in sorted((root/f'iMPACT-{section}'/'results').glob(site+'_'+kind+'_*'),reverse=True):
            if all((path/f).is_file() for f in files):
                options.append((path.name,path))
    menu = w.Dropdown(options=options+[('Rebuild Test 7 process experiment',None)],
                      description='Source',layout=w.Layout(width='90%'))
    display(menu)
    return menu


def load(root, site, maps, path):
    if path is None or '_ProcessMC_' not in path.name:
        data = joint.load(root,site,maps,path)
        return SimpleNamespace(ctx=proc.prepare(root,data),meta=data.meta,table=data.table)
    meta = pd.read_csv(path/'settings.csv').iloc[0].to_dict()
    frame = pd.read_csv(path/'draws.csv',float_precision='round_trip')
    table = pd.read_csv(path/'formulations.csv',index_col='model').loc[joint.MODELS]
    if (meta['site'] != site or len(frame) != meta['n'] or len(frame)<64 or
            not np.array_equal(frame.draw,np.arange(len(frame))) or len(table)!=8 or
            table.duplicated(multi.EQUATIONS).any()):
        raise ValueError('Check the site, draws and formulations in the Test 7 export.')
    def read(prefix, labels):
        return frame[[prefix+'_'+label for label in labels]].to_numpy(float).T
    water = read('water',joint.MODELS)
    till = read('tillage',proc.LAWS)
    y = read('combined',MODELS)
    outlet = read('outlet',joint.MODELS)
    expected = (water[:,None,:]+till[None,:,:]).reshape(y.shape)
    if (not np.isfinite(frame[INPUTS].to_numpy()).all() or not np.isfinite(y).all()
            or not np.isfinite(outlet).all() or (outlet<0).any() or not np.allclose(y,expected)):
        raise ValueError('Invalid rates or inconsistent water and tillage columns.')
    meta['source'] = path.name
    print(f"{site} · {meta['scenario']} · {meta['location']} · {len(frame)} saved draws")
    return SimpleNamespace(ctx=None,meta=meta,table=table,x=frame[INPUTS],y=y,outlet=outlet)


def generate(ctx, point, **settings):
    label, idx = ctx.points[point]
    row,col = np.unravel_index(np.flatnonzero(ctx.data.mask)[idx],ctx.data.mask.shape)
    draws = proc.sample_inputs(ctx,**settings)
    # Limit peak memory and retain only the selected cell and the outlet.
    local, yields = [], []
    for start in range(0,len(draws),128):
        chunk = draws.iloc[start:start+128]
        water, outlet = proc.route_draws(ctx,chunk.ratio.to_numpy(),chunk.TC0.to_numpy())
        sim = SimpleNamespace(water=water,draws=chunk)
        local.append(proc.at_cell(ctx,sim,idx)['Combined'])
        yields.append(outlet)
        del sim, water
    meta = dict(ctx.data.meta,**settings,location=label,row=row,col=col,
                source='Generated from '+ctx.data.meta['ensemble'],storage_pct=25)
    return SimpleNamespace(meta=meta,table=ctx.data.table,x=draws[INPUTS],
                           y=np.hstack(local),outlet=np.hstack(yields))


def compare(data, scorer, bins=4, threshold=20, repeats=30):
    x = data.x.to_numpy(float)
    active = np.ptp(x,axis=0)>0
    labels = [f for f,keep in zip(FACTORS,active) if keep]
    rows = []
    cache = {}
    above = (data.y>threshold).astype(float)
    for output, values in zip(OUTPUTS,[data.y,above,np.repeat(data.outlet,2,axis=0)]):
        for model,y in zip(MODELS,values):
            # Identical outputs have identical scores for a common design and SAFE seed.
            key = y.tobytes()
            if key not in cache:
                scores = pd.DataFrame(np.nan,index=FACTORS+['Dummy'],columns=['p05','PAWN','p95'])
                if labels and np.ptp(y)>0:
                    valid = scorer(x[:,active],y.copy(),bins=bins,repeats=repeats,
                                   seed=int(data.meta['seed']),factor_labels=labels)
                    scores.loc[valid.index] = valid
                cache[key] = scores.rename_axis('factor').reset_index()
            rows.append(cache[key].assign(model=model,output=output))
    scores = pd.concat(rows,ignore_index=True)
    table = data.table.loc[np.repeat(joint.MODELS,2),multi.EQUATIONS].copy()
    table.index = MODELS
    table['law'] = proc.LAWS*8
    table['median_net'] = np.median(data.y,axis=1)
    table['above_pct'] = above.mean(axis=1)*100
    table['gain_pct'] = (data.y<0).mean(axis=1)*100
    return SimpleNamespace(scores=scores,table=table,data=data,
                           settings=dict(data.meta,groups=bins,resamples=repeats,analysis_threshold=threshold))


def matrix(run,output):
    frame = run.scores.loc[run.scores.output==output]
    return frame.pivot(index='model',columns='factor',values='PAWN').loc[MODELS,FACTORS+['Dummy']]


def show(run,output,focus):
    table = matrix(run,output)
    settings = run.settings
    print(f"{settings['site']} · {settings['location']} ({settings['row']}, {settings['col']}) | "
          f"{settings['n']} draws · {settings['groups']} groups · seed {settings['seed']} | "
          f"{settings['passes']} passes/yr · threshold {settings['analysis_threshold']:g} t/ha/yr")
    fig,ax = plt.subplots(figsize=(10.5,6.7),layout='constrained')
    im = ax.imshow(table.to_numpy(),vmin=0,vmax=1,cmap='Blues',aspect='auto')
    ax.set(xticks=range(10),xticklabels=table.columns,yticks=range(16),yticklabels=MODELS,
           title=output+' · PAWN median KS')
    for (i,j),v in np.ndenumerate(table.to_numpy()):
        ax.text(j,i,f'{v:.2f}' if np.isfinite(v) else '—',ha='center',va='center',
                fontsize=9,color='white' if v>.56 else '#142e45')
    for i in range(2,16,2):
        ax.axhline(i-.5,lw=.6,color='grey')
    for j in [5.5,8.5]:
        ax.axvline(j,ls='--',lw=.8,color='grey')
    fig.colorbar(im,ax=ax,shrink=.75)
    plt.show()
    plt.close(fig)
    pair = [focus+'_'+law for law in proc.LAWS]
    display(run.table.loc[pair].round(2))
    bounds = run.scores.loc[(run.scores.output==output)&run.scores.model.isin(pair)]
    display(bounds.pivot(index='factor',columns='model',values=['p05','PAWN','p95'])
            .loc[FACTORS+['Dummy']].round(3))
    if output=='Outlet yield':
        print('Eight distinct outlet series. The two tillage rows share each series.')
    if table.isna().all().all():
        print('No ranking. Change the threshold, location or input widths.')


def save(destination,run):
    destination.mkdir(parents=True,exist_ok=False)
    run.scores.to_csv(destination/'pawn.csv',index=False)
    run.table.to_csv(destination/'models.csv',index_label='model')
    pd.DataFrame([run.settings]).to_csv(destination/'settings.csv',index=False)
    frame = run.data.x.copy()
    for model,y in zip(MODELS,run.data.y):
        frame['combined_'+model] = y
    for model,y in zip(joint.MODELS,run.data.outlet):
        frame['outlet_'+model] = y
    frame.to_csv(destination/'draws.csv',index_label='draw')


def explore(root,source,scorer):
    controls = {}
    if source.ctx is not None:
        example = 'Pu · ID M1-4' if source.meta['site']=='Montefrio' else 'Pu · ID FD-22'
        options = [(s,i) for i,(s,_) in enumerate(source.ctx.points)]
        controls = dict(point=w.Dropdown(description='Cell',options=options,value=dict(options).get(example,1)),
                        n=w.Dropdown(description='Draws',options=[128,256,512,1024],value=256),
                        seed=w.IntSlider(description='Seed',value=42,min=0,max=100),
                        passes=w.IntSlider(description='Passes/yr',value=2,min=0,max=5),
                        water_pct=w.IntSlider(description='Water %',value=100,step=10),
                        tillage_pct=w.IntSlider(description='Tillage %',value=100,step=10))
    bins = w.Dropdown(description='Groups',options=[4,8])
    threshold = w.FloatText(description='t/ha/yr',value=source.meta.get('threshold',20))
    output = w.ToggleButtons(options=OUTPUTS)
    focus = w.Dropdown(description='Pair',options=joint.MODELS)
    button = w.Button(description='Run SAFE × 16',button_style='success')
    panel = w.Output()
    state = dict(controls=controls,button=button,threshold=threshold,bins=bins,output=output,focus=focus)

    @panel.capture(clear_output=True,wait=True)
    def render(_):
        if 'run' in state:
            show(state['run'],output.value,focus.value)

    @panel.capture(clear_output=True,wait=True)
    def update(_):
        state.pop('run',None)
        button.disabled = True
        try:
            print('Routing shared draws and computing PAWN…',flush=True)
            params = {k:v.value for k,v in controls.items()}
            if not np.isfinite(threshold.value):
                raise ValueError('Enter a finite threshold.')
            if source.ctx is None:
                data = source
            elif params == state.get('previous'):
                data = state['data']
            else:
                data = generate(source.ctx,**params)
                state.update(previous=params,data=data)
            state['run'] = compare(data,scorer,bins.value,threshold.value)
            show(state['run'],output.value,focus.value)
        finally:
            button.disabled = False
    button.on_click(update)
    for widget in [output,focus]:
        widget.observe(render,names='value')
    items = list(controls.values())
    lines = [w.HBox(items[i:i+2]) for i in range(0,len(items),2)]
    display(w.VBox([*lines,w.HBox([bins,threshold]),button,output,focus,panel]))
    update(None)
    export_button(root/'iMPACT-Test'/'results',source.meta['site']+'_ProcessPAWN',
                  lambda path: save(path,state['run']))
    return state
