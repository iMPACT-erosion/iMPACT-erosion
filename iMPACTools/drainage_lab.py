"""Grid experiments for Start 2–4. Indices in routing tables start at zero."""
from heapq import heappop, heappush
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from .catchment_maps import read_aligned_maps, cell_area_ha, write_layer
from .dem_analysis import slope_gradient


def surface_button(dem, layer, title):
    """Render a rotatable surface on demand to keep Run All lightweight."""
    from .plot_dem import plot3d_dem_plotly
    button = w.Button(description='Explore in 3D')
    output = w.Output()

    @output.capture(clear_output=True)
    def show(_):
        plot3d_dem_plotly(dem, layer, title)
    button.on_click(show)
    display(button, output)

OFFSETS = [(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)]


def terrain_menu(root, case, stage):
    menu = w.Dropdown(description='Terrain',layout=w.Layout(width='90%'))
    def update(change=None):
        runs = root/'iMPACT-Start'/'results'
        options = [('Supplied filled DEM',None)]
        for kind in (['Flow','Fill'] if stage == 4 else ['Fill']):
            options.extend((p.parent.name,p) for p in sorted(
                runs.glob(case.value+'_'+kind+'_*/dem_fill.tif'),reverse=True))
        menu.options = options
        menu.index = 0
    case.observe(update,names='value')
    update()
    display(menu)
    return menu


def read_dem(folder, path):
    layers, grid = read_aligned_maps(folder, {'z':path})
    t = grid['transform']
    dx = np.sqrt(cell_area_ha(grid)*10000)
    if not np.allclose([t.a,t.b,t.d,t.e],[dx,0,0,-dx]):
        raise ValueError('Use square cells on a north-up metric grid.')
    return layers['z'],grid,dx


def flood(dem):
    """Priority flood from open edges. Each flat cell retains a route to an earlier cell."""
    z = np.asarray(dem,float).copy()
    rows,cols = z.shape
    valid = np.isfinite(z)
    if not valid.any():
        raise ValueError('No valid elevations.')
    seen = ~valid
    parent = np.full(z.size,-1,int)
    queue,order = [],[]
    for r,c in zip(*np.where(valid)):
        if r==0 or c==0 or r==rows-1 or c==cols-1 or not valid[r-1:r+2,c-1:c+2].all():
            seen[r,c] = True
            heappush(queue,(z[r,c],int(r),int(c)))
    while queue:
        level,r,c = heappop(queue)
        index = r*cols+c
        order.append(index)
        for dr,dc in OFFSETS:
            y,x = r+dr,c+dc
            if 0<=y<rows and 0<=x<cols and not seen[y,x]:
                seen[y,x] = True
                parent[y*cols+x] = index
                z[y,x] = max(level,z[y,x])
                heappush(queue,(z[y,x],y,x))
    return z,parent,np.asarray(order[::-1])


def pit_lab():
    slider = w.IntSlider(description='Pit floor (m)',min=90,max=104,value=96,continuous_update=False)
    def update(floor):
        z = np.array([[106,104,105],[105,floor,103],[104,100,102]],float)
        filled = flood(z)[0]
        fig,axes = plt.subplots(1,2,figsize=(6,2.7),layout='constrained')
        for ax,v,title in zip(axes,[z,filled],['Survey','After filling']):
            ax.imshow(v,cmap='YlGnBu',vmin=88,vmax=112)
            for i,j in np.ndindex(v.shape):
                ax.text(j,i,f'{v[i,j]:g}',ha='center',va='center',bbox=dict(fc='white',ec='none',alpha=.8))
            ax.set_title(title)
            ax.axis('off')
        plt.show()
        plt.close(fig)
        print(f'Added depth {filled[1,1]-floor:g} m')
    display(slider,w.interactive_output(update,{'floor':slider}))
    return slider


def route(dem, dx):
    """Steepest descent and proportional multiple flow on one acyclic elevation order."""
    z,parent,order = flood(dem)
    h,width = z.shape
    r,c = np.unravel_index(order,z.shape)
    grades = np.zeros((len(order),8))
    destinations = np.full_like(grades,-1,dtype=int)
    for j,(dr,dc) in enumerate(OFFSETS):
        y,x = r+dr,c+dc
        good = (y>=0)&(y<h)&(x>=0)&(x<width)
        dest = y[good]*width+x[good]
        destinations[good,j] = dest
        drop = z[r[good],c[good]]-z.flat[dest]
        grades[good,j] = np.where(np.isfinite(drop),np.maximum(drop,0)/(dx*np.hypot(dr,dc)),0)
    # A flat drains to its flood parent. Open edges without a lower neighbour are outlets.
    flat = (grades.max(axis=1)==0)&(parent[order]>=0)
    grades[flat] = (destinations[flat] == parent[order[flat],None])
    weights = grades / np.where(grades.sum(axis=1,keepdims=True)>0,grades.sum(axis=1,keepdims=True),1)
    best = grades.argmax(axis=1)
    downstream = np.full(z.size,-1,int)
    direction = np.full(z.size,np.nan)
    active = grades.max(axis=1)>0
    downstream[order[active]] = destinations[active,best[active]]
    direction[order] = np.where(active,2**best,0)
    d8 = np.where(np.isfinite(z.ravel()),1.,np.nan)
    multi = d8.copy()
    for i,src in enumerate(order):
        if downstream[src]>=0:
            d8[downstream[src]] += d8[src]
            for j in np.flatnonzero(weights[i]):
                multi[destinations[i,j]] += multi[src]*weights[i,j]
    sinks = order[~active]
    for acc in (d8,multi):
        assert np.isclose(acc[sinks].sum(),len(order))
    return SimpleNamespace(z=z, slope=slope_gradient(z,dx), order=order, downstream=downstream,
                           direction=direction.reshape(z.shape), d8=d8.reshape(z.shape),
                           multi=multi.reshape(z.shape),weights=weights,dest=destinations)


def basin(flow, outlet):
    keep = np.zeros(flow.z.size,bool)
    keep[outlet] = True
    for src in flow.order[::-1]:
        dst = flow.downstream[src]
        if dst>=0 and keep[dst]:
            keep[src] = True
    assert keep.sum()==flow.d8.flat[outlet]
    return keep.reshape(flow.z.shape)


def inspect_basin(flow,dx):
    ranked = flow.order[np.argsort(-flow.d8.flat[flow.order],kind='stable')]
    rank = w.IntSlider(description='Outlet rank',min=1,max=min(400,len(ranked)),value=1,continuous_update=False)
    def update(position):
        here = ranked[position-1]
        r,c = np.unravel_index(here,flow.z.shape)
        mask = basin(flow,here)
        fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
        for ax,data,title,palette in zip(axes,[np.log10(flow.d8),np.where(mask,flow.z,np.nan)],
                ['D8 · log₁₀ cells','Upstream elevation (m)'],['Blues','terrain']):
            im = ax.imshow(data,cmap=palette,interpolation='nearest')
            ax.scatter(c,r,s=85,facecolors='none',edgecolors='#c12929',linewidth=2)
            ax.set_title(title)
            ax.axis('off')
            fig.colorbar(im,ax=ax,orientation='horizontal',shrink=.8)
        plt.show()
        plt.close(fig)
        print(f'Outlet ({r}, {c}) | {mask.sum()} cells | {mask.sum()*dx**2/10000:.2f} ha')
    display(rank,w.interactive_output(update,{'position':rank}))
    return rank,ranked


def network(flow, dx):
    methods = w.ToggleButtons(options=['D8','Multiple flow'],description='Routing')
    cutoff = w.FloatSlider(description='Area (ha)',min=.05,max=3,value=.5,step=.05,continuous_update=False)
    def update(method,ha):
        counts = flow.d8 if method=='D8' else flow.multi
        area = counts*dx**2/10000
        fig,ax = plt.subplots(figsize=(7,3.6),layout='constrained')
        ax.imshow(flow.z,cmap='Greys',alpha=.45)
        ax.imshow(np.where(area>ha,1.,np.nan),cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
        ax.axis('off')
        ax.set_title(f'{method} · {(area>ha).sum()} cells above {ha:.2f} ha')
        plt.show()
        plt.close(fig)
    display(methods,cutoff,w.interactive_output(update,dict(method=methods,ha=cutoff)))
    return methods,cutoff


def save_grid(path,site,grid,layers,record):
    path.mkdir(parents=True)
    for name,(layer,unit) in layers.items():
        write_layer(path/(name+'.tif'),grid,layer,site,unit)
    pd.DataFrame([dict(site=site,**record)]).to_csv(path/'summary.csv',index=False)


def save_flow(path,site,grid,flow,dx,cutoff,source,outlet=None):
    layers = {'dem_fill' if outlet is None else 'dem_catchment':(flow.z,'m'),
              'slope':(flow.slope,'m/m'),'flow_dir_D8':(flow.direction,'D8 code')}
    width = flow.z.shape[1]
    save_grid(path,site,grid,layers,dict(source=source,threshold_ha=cutoff,cell_m=dx,outlet=outlet))
    for label,counts in [('D8',flow.d8),('Dinf',flow.multi)]:
        write_layer(path/f'flow_acc_{label}.tif',grid,counts,site,'cells')
        mask = np.where(counts*dx**2/10000<=cutoff,0.,np.nan)
        write_layer(path/f'stream_mask_{label}.tif',grid,mask,site,'hillslope = 0')
        if label=='D8':
            src = flow.order[flow.downstream[flow.order]>=0]
            dst = flow.downstream[src]
            fraction = np.ones(len(src))
        else:
            i,j = np.nonzero(flow.weights)
            src,dst,fraction = flow.order[i],flow.dest[i,j],flow.weights[i,j]
        pd.DataFrame(dict(upstream_row=src//width,upstream_col=src%width,
                          downstream_row=dst//width,downstream_col=dst%width,
                          contribution=fraction,slope=flow.slope.flat[src])).to_csv(
                              path/f'flow_routing_{label}.csv',index=False)
