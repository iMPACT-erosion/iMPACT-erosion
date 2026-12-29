"""Synthetic terrain and nested outlet experiments for iMPACT-Explore 1."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from rasterio.crs import CRS
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
from .drainage_lab import route, basin, save_grid
from .dem_analysis import ls_factor


def surface(seed, relief, roughness, size=101):
    """A sloping valley with multiscale deviations, in local metres."""
    rng = np.random.default_rng(seed)
    y,x = np.mgrid[0:1:complex(size), -1:1:complex(size)]
    valley = .55*(1-y) + .45*(x-.15*np.sin(3*np.pi*y))**2
    for sigma,weight in [(10,1.),(4,.45),(1.6,.18)]:
        noise = gaussian_filter(rng.normal(size=x.shape),sigma)
        valley += roughness/100 * weight * noise/noise.std()
    return relief*(valley-valley.min())/np.ptp(valley)


def main_path(flow):
    """Walk upstream through the highest-accumulation tributary at each junction."""
    best = {}
    for src in flow.order:
        dst = flow.downstream[src]
        if dst >= 0 and (dst not in best or flow.d8.flat[src]>flow.d8.flat[best[dst]]):
            best[dst] = src
    path = [int(np.nanargmax(flow.d8))]
    while path[-1] in best:
        path.append(best[path[-1]])
    return np.asarray(path)


def build(seed=12, relief=80, roughness=5, dx=10):
    raw = surface(seed,relief,roughness)
    flow = route(raw,dx)
    path = main_path(flow)
    r,c = np.unravel_index(path,raw.shape)
    distance = np.r_[0,np.cumsum(dx*np.hypot(np.diff(r),np.diff(c)))]
    return SimpleNamespace(raw=raw,flow=flow,path=path,r=r,c=c,distance=distance,
                           dx=dx,seed=seed,relief=relief,roughness=roughness)


def select(model, upstream):
    i = round((len(model.path)-1)*upstream/100)
    idx = model.path[i]
    mask = basin(model.flow,idx)
    return SimpleNamespace(model=model,i=i,mask=mask,upstream=upstream,
                           area=mask.sum()*model.dx**2/10000)


def overview(view):
    m,i = view.model,view.i
    fig,axes = plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,v,title,colours in zip(axes,
            [m.raw,np.log10(m.flow.d8),np.where(view.mask,m.flow.z,np.nan)],
            ['1   Terrain (m)','2   D8 · log₁₀ cells','3   Upstream area (ha)'],
            ['terrain','Blues','terrain']):
        if ax==axes[2]:
            ax.imshow(m.flow.z,cmap='Greys',alpha=.25)
        ax.imshow(v,cmap=colours,interpolation='nearest')
        ax.axis('off')
        ax.set_title(title,weight='bold',color='#173e4a',fontsize=11)
        if ax!=axes[0]:
            ax.plot(m.c,m.r,color='#132d4b',lw=1.6)
            ax.scatter(m.c[i],m.r[i],s=88,c='#e54e21',edgecolor='white',linewidth=1.5,zorder=4)
    for ax,label in zip(axes,[f'{m.relief} m of relief', 'Follow the main branch',
                              f'{view.area:.2f} ha drain to the red point']):
        ax.text(.5,-.05,label,va='top',ha='center',transform=ax.transAxes,fontsize=10)
    return fig


def landscape_lab():
    seed = w.IntSlider(description='Seed',value=12,min=1,max=100,continuous_update=False)
    relief = w.IntSlider(description='Relief (m)',value=80,min=20,max=140,step=10,continuous_update=False)
    rough = w.IntSlider(description='Roughness',value=5,min=0,max=12,continuous_update=False)
    move = w.IntSlider(description='Upstream %',value=25,min=0,max=95,step=5,continuous_update=False)
    state = {}
    def update(seed,relief,roughness,upstream):
        key = seed,relief,roughness
        model = state['view'].model if state.get('key')==key else build(*key)
        v = select(model,upstream)
        state.update(view=v,key=key)
        fig = overview(v)
        plt.show()
        plt.close(fig)
        fig,(a,b) = plt.subplots(1,2,figsize=(10,2.6),layout='constrained')
        for ax,series,label in [(a,model.flow.z.flat[model.path],'Elevation (m)'),
                                (b,model.flow.d8.flat[model.path]*model.dx**2/10000,'Upstream area (ha)')]:
            ax.plot(model.distance,series,color='#146e68')
            ax.scatter(model.distance[v.i],series[v.i],color='#e54e21',zorder=4)
            ax.set(xlabel='Distance upstream (m)',ylabel=label)
        plt.show()
        plt.close(fig)
        print(f'Outlet ({model.r[v.i]}, {model.c[v.i]}) | {v.mask.sum()} cells | {v.area:.2f} ha')
    out = w.interactive_output(update,dict(seed=seed,relief=relief,roughness=rough,upstream=move))
    display(w.VBox([w.HBox([seed,rough]),w.HBox([relief,move]),out]))
    return state


def relief_test(view,threshold):
    m = view.model
    doubled = route(2*m.raw,m.dx)
    assert np.array_equal(m.flow.downstream,doubled.downstream)
    hills = view.mask & (m.flow.d8*m.dx**2/10000 <= threshold)
    if not hills.any():
        raise ValueError('Increase the channel threshold to include hillslopes.')
    layers = []
    for flow in (m.flow,doubled):
        ls = ls_factor(flow.slope,flow.d8,m.dx)[2]
        layers.append(np.where(hills,ls,np.nan))
    return layers


def save_landscape(destination,view,threshold,base,trial):
    m,i = view.model,view.i
    crs = CRS.from_wkt('LOCAL_CS["Synthetic catchment",LOCAL_DATUM["Local",0],UNIT["metre",1]]')
    grid = dict(height=m.raw.shape[0],width=m.raw.shape[1],crs=crs,
                transform=from_origin(0,m.raw.shape[0]*m.dx,m.dx,m.dx))
    layers = dict(dem=(m.raw,'m'), dem_fill=(m.flow.z,'m'),flow_acc_D8=(m.flow.d8,'cells'),
                  basin=(view.mask.astype(float),'0 or 1'),LS=(base,'dimensionless'),
                  LS_double_relief=(trial,'dimensionless'))
    settings = dict(seed=m.seed,relief_m=m.relief,roughness=m.roughness,cell_m=m.dx,
                    upstream_pct=view.upstream,outlet_row=m.r[i],outlet_col=m.c[i],
                    area_ha=view.area,channel_threshold_ha=threshold)
    save_grid(destination,'Synthetic',grid,layers,settings)
    pd.DataFrame(dict(row=m.r,col=m.c,distance_m=m.distance,elevation_m=m.flow.z.flat[m.path],
                      area_ha=m.flow.d8.flat[m.path]*m.dx**2/10000)).to_csv(
                          destination/'profile.csv',index=False)
