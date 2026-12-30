"""Western-only calibration of signed water and tillage redistribution in Test 9."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import process_monte_carlo as proc, joint_monte_carlo as joint, observed_erosion
from .catchment_maps import write_layer

C = np.arange(21)/50
TC = np.arange(5,46,5)
K = np.arange(19)/20
MODELS = [m+'_'+law for m in joint.MODELS for law in proc.LAWS]


def choose(folder):
    tracer = w.Dropdown(description='FRN',options=[s for s in ('Pu','Cs')
                        if (folder/'soil_loss'/f'SL_{s}.xlsx').exists()])
    sign = w.Dropdown(description='Assume',options=[('Positive Z = loss',1),('Positive Z = gain',-1)])
    display(w.HBox([tracer,sign]))
    return tracer, sign


def prepare(root, ensemble, maps, tracer, sign, boundary=None):
    if sign not in (-1,1):
        raise ValueError('Specify a sign hypothesis.')
    ctx = proc.prepare(root,ensemble)
    raw = observed_erosion.load_site(ctx.net.folder).tables[tracer]
    pts = raw.loc[maps.valid[raw.row.to_numpy(), raw.col.to_numpy()]].copy()
    # Test 6 keeps the original Test 9 boundary even for signed comparisons.
    if boundary is None:
        boundary = pts.loc[pts.Z >= 0,'col'].quantile(.70)
        if tracer == 'Pu':
            boundary = min(boundary,pts.col.quantile(.70))
    inside = ensemble.mask[pts.row.to_numpy(),pts.col.to_numpy()]
    pts = pts.loc[inside,['ID','X','Y','row','col','Z']].reset_index(drop=True)
    pts['fit'] = pts.col <= boundary
    pts.loc[~pts.fit,'Z'] = np.nan
    pts['target'] = sign * pts.Z
    if pts.fit.sum()<2 or (~pts.fit).sum()<2:
        raise ValueError('Too few shared sites. Try the rebuilt Start 10 ensemble.')
    idx = np.full(ensemble.mask.shape,-1,dtype=int)
    idx[ensemble.mask] = np.arange(ensemble.mask.sum())
    cells = idx[pts.row.to_numpy(),pts.col.to_numpy()]
    cover,capacity = np.repeat(C,len(TC)),np.tile(TC,len(C))
    water,outlet = proc.route_draws(ctx,cover/ensemble.meta['C'],capacity)
    print(f"{tracer} · assumed positive Z = {'loss' if sign==1 else 'gain'} | "
          f"{pts.fit.sum()} west | {(~pts.fit).sum()} east reserved | P = {ensemble.meta['P']:g}")
    return SimpleNamespace(ctx=ctx,points=pts,cells=cells,west=cells[pts.fit.to_numpy()],
                           target=pts.loc[pts.fit,'target'].to_numpy(),boundary=boundary,
                           tracer=tracer,sign=sign,water=water,outlet=outlet,cover=cover,capacity=capacity)


def rates(data,model,route,k):
    m,t = divmod(MODELS.index(model),2)
    return data.water[m,route].astype(float) + k*data.ctx.basis[t]


def manual(data):
    model = w.Dropdown(description='Model',options=MODELS)
    def slider(name,values,value):
        return w.SelectionSlider(description=name,options=list(values),value=value,continuous_update=False)
    cover,capacity,k = slider('C',C,.20),slider('TC₀',TC,20),slider('k',K,.45)
    def draw(name,c,tc,kt):
        route = np.flatnonzero((data.cover==c)&(data.capacity==tc))[0]
        m,t = divmod(MODELS.index(name),2)
        y = rates(data,name,route,kt)[data.west]
        fig,(ax,bars) = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
        bounds = [min(y.min(),data.target.min()),max(y.max(),data.target.max())]
        ax.plot(bounds,bounds,'--',color='grey')
        ax.scatter(data.target,y,color='#19786d')
        ax.set(xlabel='Assumed FRN (t/ha/yr)',ylabel='Net loss (t/ha/yr)',title='Western cores')
        x = np.arange(len(y))
        bars.bar(x-.18,data.water[m,route,data.west],.36,label='Water',color='#267ca2')
        bars.bar(x+.18,kt*data.ctx.basis[t,data.west],.36,label='Tillage',color='#c47438')
        bars.axhline(0,color='grey',lw=.8)
        bars.set(xticks=x,xticklabels=data.points.loc[data.points.fit,'ID'].astype(str),
                 ylabel='Signed rate (t/ha/yr)',title='Contributions at each core')
        bars.tick_params(axis='x',rotation=90,labelsize=8)
        bars.legend(fontsize=8)
        plt.show()
        plt.close(fig)
        print(f'Western RMSE {np.mean((y-data.target)**2)**.5:.3f} t/ha/yr | Outlet {data.outlet[m,route]:.2f} t/yr')
    out = w.interactive_output(draw,dict(name=model,c=cover,tc=capacity,kt=k))
    display(w.VBox([w.HBox([model,cover]),w.HBox([capacity,k]),out]))
    return model,cover,capacity,k


def fit(data):
    frames = []
    for j,model in enumerate(MODELS):
        m,t = divmod(j,2)
        water = data.water[m][:,data.west].astype(float)
        tillage = K[:,None]*data.ctx.basis[t,data.west]
        errors = water[:,None,:]+tillage[None,:,:]-data.target
        frames.append(pd.DataFrame(dict(model=model,route=np.repeat(np.arange(len(water)),len(K)),
            C=np.repeat(data.cover,len(K)),TC0=np.repeat(data.capacity,len(K)),k=np.tile(K,len(water)),
            RMSE=np.sqrt(np.mean(errors**2,axis=2)).ravel(),MAE=np.abs(errors).mean(axis=2).ravel(),
            bias=errors.mean(axis=2).ravel(),outlet_t_yr=np.repeat(data.outlet[m],len(K)))))
    grid = pd.concat(frames,ignore_index=True)
    grid.index.name = 'candidate'
    best = grid.loc[grid.groupby('model',sort=False).RMSE.idxmin()].copy()
    initial = grid.loc[(grid.C==.2)&(grid.TC0==20)&(grid.k==.45)]
    best['initial_RMSE'] = initial.RMSE.to_numpy()
    best['bounds'] = [', '.join(f'{name}={row[name]:g}' for name,values in
                      [('C',C),('TC0',TC),('k',K)] if row[name] in (values.min(),values.max()))
                      for _,row in best.iterrows()]
    best['at_bound'] = best.bounds.ne('')
    return grid,best


def check_bounds(data,grid,best):
    """Challenge the lower capacity limit without changing the registered grid."""
    cover = np.repeat(C,2)
    capacity = np.tile([1.,2.5],len(C))
    water,_ = proc.route_draws(data.ctx,cover/data.ctx.data.meta['C'],capacity)
    rows = []
    for j,model in enumerate(MODELS):
        m,t = divmod(j,2)
        w = water[m][:,data.west].astype(float)
        till = K[:,None]*data.ctx.basis[t,data.west]
        score = np.sqrt(np.mean((w[:,None,:]+till[None,:,:]-data.target)**2,axis=2))
        i,h = np.unravel_index(score.argmin(),score.shape)
        rows.append([model,cover[i],capacity[i],K[h],score[i,h]])
    extra = pd.DataFrame(rows,columns=['model','test_C','test_TC0','test_k','test_RMSE']).set_index('model')
    extra['grid_RMSE'] = best.set_index('model').RMSE
    extra['improvement'] = extra.grid_RMSE-extra.test_RMSE
    for value in (0.,.45):
        extra[f'grid_RMSE_k={value:g}'] = grid.loc[grid.k==value].groupby('model').RMSE.min()
    return extra


def accepted(grid,pct):
    limit = grid.RMSE.min()*(1+pct/100)
    return grid.loc[grid.RMSE<=limit+1e-10]


def contrasts(data,grid,extra_pct=5):
    allowance = w.FloatSlider(description='Extra %',min=0,max=max(50,extra_pct),value=extra_pct,continuous_update=False)
    focus = w.Dropdown(description='Profile',options=MODELS)
    outcome = w.ToggleButtons(options=['Outlet yield','Cover C','Tillage k','Capacity'])
    def draw(pct,model,contrast):
        pool = accepted(grid,pct)
        field = dict(zip(outcome.options,['outlet_t_yr','C','k','TC0']))[contrast]
        lo,hi = pool[field].idxmin(),pool[field].idxmax()
        show = pool.loc[[lo,hi]].drop_duplicates()
        print(f'{len(pool):,} candidates from {pool.model.nunique()}/16 formulations | '
              f'Global RMSE limit {grid.RMSE.min()*(1+pct/100):.3f} t/ha/yr')
        display(show.round(4))
        profile = grid.loc[grid.model==model].groupby(['TC0','C']).RMSE.min().unstack()
        fig,(ax,b) = plt.subplots(1,2,figsize=(10,4),layout='constrained')
        im = ax.imshow(profile,aspect='auto',origin='lower',cmap='viridis_r')
        ax.set(xticks=range(0,len(C),5),xticklabels=C[::5],yticks=range(len(TC)),yticklabels=TC,
               xlabel='C',ylabel='TC₀ (t/yr)',title=model+' · lowest RMSE over k')
        ok = profile.to_numpy() <= grid.RMSE.min()*(1+pct/100)+1e-10
        r,c = np.where(ok)
        ax.scatter(c,r,s=23,facecolors='none',edgecolors='white')
        fig.colorbar(im,ax=ax,label='t/ha/yr',shrink=.8)
        def prediction(i):
            row = pool.loc[i]
            return rates(data,row.model,int(row.route),row.k)
        diff = prediction(hi)-prediction(lo)
        vmax = max(1e-6,np.abs(diff).max())
        im = b.imshow(proc.grid(data.ctx.data,diff),cmap='RdBu_r',vmin=-vmax,vmax=vmax,
                      interpolation='nearest')
        west = data.points.loc[data.points.fit]
        b.scatter(west.col,west.row,s=20,facecolors='none',edgecolors='black')
        b.set_title('High − low · '+contrast)
        b.set_axis_off()
        fig.colorbar(im,ax=b,label='Net loss difference (t/ha/yr)',shrink=.8)
        plt.show()
        plt.close(fig)
        if lo==hi:
            print('No contrast in this quantity. Try a wider allowance or a different quantity.')
        else:
            print(f'Mean absolute difference over shared hillslopes {np.abs(diff).mean():.2f} t/ha/yr')
    out = w.interactive_output(draw,dict(pct=allowance,model=focus,contrast=outcome))
    display(w.VBox([w.HBox([allowance,focus]),outcome,out]))
    return allowance


def save(destination,data,grid,best,pct):
    destination.mkdir(parents=True,exist_ok=False)
    ensemble = data.ctx.data
    pool = accepted(grid,pct)
    pts = data.points.copy()
    for row in best.itertuples():
        y = rates(data,row.model,row.route,row.k)
        pts[row.model] = y[data.cells]
        write_layer(destination/(row.model+'.tif'),ensemble.grid,proc.grid(ensemble,y),
                    ensemble.meta['site'],'t/ha/yr')
    pts.to_csv(destination/'points.csv',index=False)
    grid.assign(accepted=grid.index.isin(pool.index)).to_csv(destination/'candidates.csv')
    best.assign(accepted=best.index.isin(pool.index)).to_csv(destination/'fits.csv')
    ensemble.table.to_csv(destination/'formulations.csv',index_label='water_model')
    settings = dict(ensemble.meta,tracer=data.tracer,sheet='1',Z_multiplier=data.sign,
                    objective='Western RMSE',west_max_column=data.boundary,
                    allowance_pct=pct,storage_pct=25,units='t/ha/yr',k_units='t/m/yr',
                    calibration='Exploratory signed FRN hypothesis',tie_rule='first minimum in C, TC0, k order')
    pd.DataFrame([settings]).to_csv(destination/'settings.csv',index=False)
