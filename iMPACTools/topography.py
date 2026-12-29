"""Terrain experiments and map selection for iMPACT-Start 8 and 10."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

from .catchment_maps import read_aligned_maps, cell_area_ha
from .dem_analysis import slope_terms
from .rusle_viewer import _layer, show_explorer

FILES = dict(dem='topo/dem_catchment.tif', slope='topo/slope.tif',
             D8='flow/flow_acc_D8.tif', Dinf='flow/flow_acc_Dinf.tif',
             mask='flow/stream_mask_D8.tif')


def load_terrain(folder):
    maps, grid = read_aligned_maps(folder, FILES)
    ha = cell_area_ha(grid)
    dx = np.sqrt(ha * 10000)
    t = grid['transform']
    if not np.allclose([t.a, t.b, t.d, t.e], [dx, 0, 0, -dx]):
        raise ValueError('Use a north-up square grid.')
    inside = np.isfinite(maps['dem'])
    valid = inside & np.isfinite(maps['slope'])
    for name in ('D8', 'Dinf'):
        valid &= np.isfinite(maps[name]) & (maps[name] >= 1)
    hills = valid & np.isfinite(maps['mask'])
    if not hills.any():
        raise ValueError('No valid hillslope cells.')
    return SimpleNamespace(grid=grid, dx=dx, ha=ha, inside=inside, valid=valid, hills=hills,
                           slope=np.where(valid, maps['slope'], np.nan),
                           counts={k: np.where(valid, maps[k], np.nan) for k in ('D8','Dinf')})


def uniform_plot(grade, length):
    """Mean LS for a uniform plot, using percent gradient and horizontal metres."""
    S, m = slope_terms(grade / 100)
    L = (length / 22.13)**m
    return L, S, L*S


def plot_experiment():
    controls = dict(grade=w.FloatSlider(description='Slope (%)', min=0, max=35, step=.5,
                                        value=9, continuous_update=False),
                    length=w.FloatSlider(description='Length (m)', min=5, max=150, step=1,
                                         value=45, continuous_update=False))

    def update(grade, length):
        L, S, LS = uniform_plot(grade, length)
        fig, (a,b) = plt.subplots(1,2, figsize=(10,3.2), layout='constrained')
        for g,d,label,col in [(9,22.13,'Unit plot','#986134'),(grade,length,'Your plot','#126c68')]:
            a.plot([0,d],[0,-g*d/100], 'o-', color=col, label=label)
            x = np.linspace(1,150,200)
            b.plot(x, uniform_plot(g,x)[2],color=col,label=label)
        a.set(xlim=(-2,155),ylim=(-54,4),xlabel='Horizontal distance (m)',ylabel='Height relative to crest (m)')
        a.legend()
        b.scatter([22.13,length],[uniform_plot(9,22.13)[2],LS],color=['#986134','#126c68'],zorder=4)
        b.set(xlabel='Plot length (m)',ylabel='Mean LS',ylim=(0,30))
        plt.show()
        plt.close(fig)
        print(f'L = {L:.3f} | S = {S:.3f} | LS = {LS:.3f} | Loss = {700*.03*.15*LS:.2f} t/ha/yr')
    display(*controls.values(), w.interactive_output(update, controls))
    return controls


def routing_menu():
    menu = w.ToggleButtons(options=['Dinf','D8'], description='Routing')
    display(menu)
    return menu


def explore_ls(site, terrain, method, factors, alternative):
    valid = terrain.hills
    L, S, LS = factors
    grade = terrain.slope * 100
    count = terrain.counts[method]
    layers = {}
    for key, values, units, cmap in [
            ('Slope',grade,'Gradient (%)','YlGn'),
            ('Area',count*terrain.ha,'Contributing area (ha)','Blues'),
            ('L',L,'Length factor','YlOrBr'), ('S',S,'Steepness factor','YlGn'),
            ('LS',LS,'Combined factor','YlOrRd')]:
        v = np.where(valid, values, np.nan)
        layers[key] = _layer(v,cmap,units,0,np.nanpercentile(v,98),4 if key=='Area' else 2)
    cells = {int(i): [float(x.flat[i]) for x in (grade,count,LS,L,S,alternative)]
             for i in np.flatnonzero(valid)}
    show_explorer(dict(mode='terrain',site=f'{site} · {method}',height=L.shape[0],width=L.shape[1],
                       layers=layers,cells=cells,ha=terrain.ha))


def channel_experiment(terrain, method, raw):
    count = terrain.counts[method]
    mask = terrain.hills
    limit = np.nanpercentile(raw[mask],98)
    slider = w.FloatSlider(description='Cutoff (ha)',min=.05,max=3,step=.05,value=.5,continuous_update=False)

    def update(cutoff):
        trial = terrain.valid & (count * terrain.ha <= cutoff)
        fig, axes = plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
        for ax,keep,title in zip(axes, (mask,trial), ('Supplied D8 mask',f'{method} area cutoff')):
            image = ax.imshow(np.where(keep,raw,np.nan),cmap='YlOrRd',vmin=0,vmax=limit,interpolation='nearest')
            ax.set_title(f'{title} · {keep.sum()*terrain.ha:.2f} ha')
            ax.set_axis_off()
        fig.colorbar(image,ax=axes,label='LS',extend='max')
        plt.show()
        plt.close(fig)
        print(f'Mean LS | Supplied {raw[mask].mean():.2f} | Trial {raw[trial].mean():.2f}')
    display(slider,w.interactive_output(update,dict(cutoff=slider)))
    return slider


def choose_ls(root, case):
    menu = w.Dropdown(description='LS map',layout=w.Layout(width='90%'))
    def update(change=None):
        runs = sorted((root / 'iMPACT-Start' / 'results').glob(case.value+'_LS_*/LS_factor.tif'), reverse=True)
        menu.options = [('Supplied LS map',None)] + [(path.parent.name,path) for path in runs]
        menu.index = 0
    update()
    case.observe(update,names='value')
    display(menu)
    return menu
