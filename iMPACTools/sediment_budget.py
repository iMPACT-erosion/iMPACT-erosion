"""Annual teaching budget on the supplied single-outlet D8 graphs."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from .catchment_maps import read_aligned_maps, load_rusle_maps, write_layer
from .observed_erosion import load_site


def choose_source(root, site):
    choices = [('Rebuild Start 10 · R 700, supplied K and LS, C 0.20, P 1', None)]
    for path in sorted((root/'iMPACT-Start'/'results').glob(site+'_RUSLE_*'), reverse=True):
        for name in ['baseline', 'scenario']:
            file = path/(name+'.tif')
            if file.exists():
                choices.append((path.name+' · '+name, file))
    menu = w.Dropdown(options=choices, description='Gross loss', layout=w.Layout(width='95%'))
    display(menu)
    return menu


def load(root, site, path):
    folder = root/'Case_studies'/site
    files = dict(z='topo/dem_catchment.tif', h='flow/stream_mask_D8.tif', a='flow/flow_acc_D8.tif')
    if path:
        files['gross'] = path.resolve()
    d, grid = read_aligned_maps(folder, files)
    maps = load_rusle_maps(folder)
    z = d['z']
    inside = np.isfinite(z)
    hills = inside & np.isfinite(d['h'])
    gross = d['gross'] if path else 700 * maps.K * maps.LS * .20
    active = hills & np.isfinite(gross)
    if not active.any() or (gross[active] < 0).any():
        raise ValueError('Check the hillslope loss input.')
    # The final placeholder in each distributed file has zero contribution.
    links = pd.read_csv(folder/'flow/flow_routing_D8.csv').query('contribution > 0')
    u, v = [np.ravel_multi_index(links.iloc[:, i:i+2].to_numpy().T, z.shape) for i in [0,2]]
    outlets = np.setdiff1d(np.flatnonzero(inside), u)
    if (len(outlets)!=1 or len(np.unique(u))!=len(u) or not np.allclose(links.contribution,1)
            or not inside.flat[u].all() or not inside.flat[v].all()
            or np.any(z.flat[u] <= z.flat[v]) or np.any(~hills.flat[u] & hills.flat[v])
            or hills.flat[outlets[0]]):
        raise ValueError('Use a downhill, single-outlet D8 network with connected channels.')
    outlet = int(outlets[0])
    order = np.argsort(-z.flat[u])
    u, v = u[order], v[order]
    dx = np.sqrt(maps.cell_ha*10000)
    r, c = np.unravel_index(u, z.shape)
    rr, cc = np.unravel_index(v, z.shape)
    length = dx*np.hypot(r-rr, c-cc)
    gradient = np.zeros_like(z)
    gradient.flat[u] = (z.flat[u]-z.flat[v])/length
    area = np.where(inside, maps.cell_ha, np.nan)
    for i, j in zip(u,v):
        area.flat[j] += area.flat[i]
    if not np.allclose(area[inside], d['a'][inside]*maps.cell_ha):
        raise ValueError('The D8 graph and the supplied flow accumulation differ.')
    source = str(path.relative_to(root)) if path else 'Start 10 default factors'
    return SimpleNamespace(site=site, folder=folder, source=source, grid=grid, inside=inside,
                           hills=hills, active=active, gross=np.where(active,gross,np.nan),
                           ha=maps.cell_ha, area=area, gradient=gradient, u=u, v=v, outlet=outlet)


def route(data, capacity=20., retention=0):
    """Annual throughput in t/yr. Channel storage is a single reach-scale term."""
    if np.isnan(capacity) or capacity < 0 or not 0 <= retention <= 100:
        raise ValueError('Check transport capacity and retention.')
    supply = np.where(data.active, data.gross*data.ha, 0.)
    incoming = np.zeros_like(supply)
    sent = np.zeros_like(supply)
    deposited = np.zeros_like(supply)
    tc = np.full_like(supply, np.inf)
    h = data.hills
    tc[h] = capacity * data.area[h]**.7 * data.gradient[h]/.10
    for i, j in zip(data.u, data.v):
        available = incoming.flat[i] + supply.flat[i]
        sent.flat[i] = min(available, tc.flat[i])
        deposited.flat[i] = available - sent.flat[i]
        incoming.flat[j] += sent.flat[i]
    delivered = incoming.flat[data.outlet]
    stored = delivered*retention/100
    exported = delivered-stored
    sent.flat[data.outlet] = exported
    gross, deposit = supply.sum(), deposited.sum()
    net = np.where(h, (supply-deposited)/data.ha, np.nan)
    error = gross-deposit-stored-exported
    if not np.isclose(error, 0, atol=1e-8) or not np.isclose(np.nansum(net)*data.ha, delivered):
        raise ArithmeticError('Sediment balance failed.')
    summary = dict(gross=gross, deposition=deposit, net_hillslope=gross-deposit,
                   channel_storage=stored, yield_t_yr=exported,
                   specific_yield=exported/data.area.flat[data.outlet],
                   SDR=exported/gross if gross>0 else np.nan, balance_error=error)
    return SimpleNamespace(net=net, deposition=np.where(h,deposited/data.ha,np.nan),
                           flux=np.where(data.inside,sent,np.nan), incoming=incoming,
                           tc=np.where(h,tc,np.nan), summary=summary)


def explore(data):
    capacity = w.FloatSlider(description='TC₀ (t/yr)',min=0,max=100,step=1,value=20,continuous_update=False)
    retention = w.IntSlider(description='Storage (%)',min=0,max=100,step=5,value=25,continuous_update=False)
    def draw(k, hold):
        run = route(data,k,hold)
        fig, axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
        high = max(1,np.nanpercentile(data.gross,98))
        for ax, values, title, cmap, lo, hi in [
                (axes[0,0], data.gross, 'Gross source', 'YlOrRd', 0, high),
                (axes[0,1], run.deposition, 'Hillslope deposition', 'Blues', 0, high),
                (axes[1,0], run.net, 'Net · blue gains, red loses', 'RdBu_r', -high, high)]:
            im = ax.imshow(values, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            ax.set_title(title)
            ax.set_axis_off()
            fig.colorbar(im,ax=ax,label='t/ha/yr',shrink=.8,extend='both' if lo<0 else 'max')
        b=axes[1,1]
        d=run.summary
        vals=[d[key] for key in ['deposition','channel_storage','yield_t_yr']]
        bars=b.barh(['Hillslope','Channel','Outlet'],vals,color=['#5181b4','#937450','#117565'])
        b.bar_label(bars,fmt='%.1f',padding=3)
        b.set(xlabel='Mass (t/yr)',title='Where does the gross source go?',xlim=(0,max(1,d['gross']*1.18)))
        plt.show()
        plt.close(fig)
        print(f"Gross {d['gross']:.2f} | Net hillslope {d['net_hillslope']:.2f} | Outlet {d['yield_t_yr']:.2f} t/yr")
        print(f"SDR {d['SDR']:.1%} | Specific yield {d['specific_yield']:.2f} t/ha/yr | Balance {d['balance_error']:.2e} t/yr")
    panel=w.interactive_output(draw,dict(k=capacity,hold=retention))
    display(w.VBox([w.HBox([capacity,retention]),panel]))
    return capacity,retention


def trace(data, run):
    """Follow a D8 path and expose the local balance at each link."""
    downstream = dict(zip(data.u, data.v))
    high = np.nanargmax(data.gross)
    options = [('Highest source', high), ('Most deposition on a source cell',
               np.nanargmax(np.where(data.active, run.deposition, np.nan)))]
    if np.nanmin(run.net) < 0:
        options.append(('Largest net gain', np.nanargmin(run.net)))
    menu = w.Dropdown(options=options, description='Start at',layout=w.Layout(width='410px'))
    def show(start):
        path = [start]
        while path[-1] != data.outlet:
            path.append(downstream[path[-1]])
        r,c = np.unravel_index(path, data.inside.shape)
        fig, ax = plt.subplots(figsize=(7,3.8),layout='constrained')
        im = ax.imshow(np.log10(data.area), cmap='Blues', interpolation='nearest')
        ax.plot(c,r,color='#b74112',lw=2)
        ax.scatter(c[0],r[0],facecolors='none',edgecolors='#b74112',s=90,label='Start')
        ax.scatter(c[-1],r[-1],marker='*',s=100,color='black',label='Outlet')
        ax.legend(fontsize=8)
        ax.set_axis_off()
        fig.colorbar(im,ax=ax,label='log₁₀ contributing area (ha)')
        plt.show()
        plt.close(fig)
        ledger = pd.DataFrame(dict(row=r,col=c,area_ha=data.area[r,c],
            incoming=run.incoming[r,c],local=np.nan_to_num(data.gross[r,c])*data.ha,
            capacity=run.tc[r,c],deposit=np.nan_to_num(run.deposition[r,c])*data.ha,
            outgoing=run.flux[r,c],channel_storage=0.))
        ledger.loc[len(path)-1,'channel_storage'] = run.summary['channel_storage']
        assert np.allclose(ledger.incoming+ledger.local,
                           ledger.deposit+ledger.outgoing+ledger.channel_storage)
        display(ledger.round(4))
    display(menu,w.interactive_output(show,dict(start=menu)))
    return menu


def choose_tillage(root, site):
    choices = [('Rebuild Start 5 reference · both axes, two passes/yr', None)]
    folder = root / 'iMPACT-Start' / 'results'
    for run in sorted(folder.glob(site + '_Tillage_*'), reverse=True):
        for name in ('reference', 'scenario'):
            path = run / (name + '.tif')
            if path.is_file():
                choices.append((run.name + ' · ' + name, path))
    menu = w.Dropdown(options=choices, description='Tillage', layout=w.Layout(width='95%'))
    display(menu)
    return menu


def load_tillage(data, path):
    from .tillage_erosion import redistribution
    import rasterio

    files = {'dem': 'topo/dem_catchment.tif'}
    if path is not None:
        with rasterio.open(path) as src:
            tags = src.tags()
            if tags.get('case_study') != data.site or tags.get('units') != 't/ha/yr':
                raise ValueError('Choose a Start 5 export for this catchment in t/ha/yr.')
        files['tillage'] = path.resolve()
    layers, grid = read_aligned_maps(data.folder, files)
    if path is not None:
        return layers['tillage']
    dx = np.sqrt(data.ha * 10000)
    t = grid['transform']
    if not np.allclose([t.a, t.b, t.d, t.e], [dx, 0, 0, -dx]):
        raise ValueError('Start 5 requires a north-up DEM with square cells.')
    return redistribution(layers['dem'], dx, 0.15 * 1.5 * 1.0 * 2, 'Both axes')


def field_pairs(data, run, tillage, combined, sites, convention):
    rc = (sites.row.to_numpy(), sites.col.to_numpy())
    ok = np.isfinite(combined[rc])
    view = sites.loc[ok, ['ID', 'X', 'Y', 'row', 'col', 'Z']].copy()
    for name, layer in [('Gross', data.gross), ('Deposition', run.deposition),
                        ('Water', run.net), ('Tillage', tillage), ('Combined', combined)]:
        view[name] = layer[rc][ok]
    if convention:
        view['Assumed FRN'] = convention * view.Z
        view['Change in absolute error'] = (abs(view.Combined - view['Assumed FRN'])
                                            - abs(view.Water - view['Assumed FRN']))
    return view


def inspect_sites(data, run, tillage, combined):
    tables = load_site(data.folder).tables
    sources = {key: frame for key, frame in tables.items() if key in ['Pu', 'Cs']}
    source = w.Dropdown(description='Tracer', options=list(sources))
    sign = w.Dropdown(description='Z meaning', options=[('Unverified', 0), ('Positive loss (hypothesis)', 1),
                                                       ('Positive gain (hypothesis)', -1)])
    common = np.isfinite(combined)
    layers = {'Water': run.net, 'Tillage': tillage, 'Combined': combined}
    limit = max(1., np.percentile(np.abs([x[common] for x in layers.values()]), 98))

    def show(tracer, convention):
        sites = sources[tracer]
        view = field_pairs(data, run, tillage, combined, sites, convention)
        print(f'{len(view)} of {len(sites)} {tracer} samples inside the DEM on common hillslopes.')
        if view.empty:
            print('No overlapping points. Try another map or tracer.')
            return
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout='constrained')
        for ax, (label, layer) in zip(axes, layers.items()):
            im = ax.imshow(np.where(common, layer, np.nan), cmap='RdBu_r', vmin=-limit,
                           vmax=limit, interpolation='nearest')
            ax.scatter(view.col, view.row, s=12, facecolors='none', edgecolors='black', lw=.7)
            ax.set_title(label)
            ax.set_axis_off()
        fig.colorbar(im, ax=axes, label='Net loss (t/ha/yr)', shrink=.8, extend='both')
        plt.show()
        plt.close(fig)
        if convention:
            print('Hypothetical comparison only. Each sample has equal weight.')
            obs = view['Assumed FRN']
            predictions = view[['Gross', 'Water', 'Tillage', 'Combined']]
            errors = predictions.sub(obs, axis=0)
            display(pd.DataFrame({'Bias': errors.mean(), 'MAE': errors.abs().mean(),
                                  'RMSE': np.sqrt((errors**2).mean())}).round(2))
            fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True,
                                     layout='constrained')
            values = view[['Assumed FRN', *layers]].to_numpy()
            for ax, label in zip(axes, layers):
                ax.plot([values.min(), values.max()], [values.min(), values.max()], '--', color='grey')
                ax.scatter(obs, view[label], color='#146a70', alpha=.7)
                ax.set(title=label, xlabel=f'Assumed {tracer} net loss (t/ha/yr)', aspect='equal')
            axes[0].set_ylabel('Model (t/ha/yr)')
            plt.show()
            plt.close(fig)
            view = view.sort_values('Change in absolute error')
        display(view.round(3))

    display(w.VBox([w.HBox([source, sign]), w.interactive_output(show, dict(tracer=source, convention=sign))]))
    return source, sign, sources


def save_comparison(destination, data, run, tillage, combined, path, tracer, sign, sources):
    for name, layer in [('tillage_net', tillage), ('combined_net', combined)]:
        write_layer(destination / (name + '.tif'), data.grid, layer, data.site, 't/ha/yr')
    pairs = field_pairs(data, run, tillage, combined, sources[tracer], sign)
    pairs['tracer'] = tracer
    pairs['Z_hypothesis'] = {0: 'unverified', 1: 'positive loss', -1: 'positive gain'}[sign]
    pairs['tillage_source'] = '/'.join(path.parts[-2:]) if path else 'Start 5 reference rebuilt'
    pairs.to_csv(destination / 'FRN_pairs.csv', index=False)


def save(destination,data,run,k,hold):
    destination.mkdir(parents=True,exist_ok=False)
    for name,layer,unit in [('gross',data.gross,'t/ha/yr'),('deposition',run.deposition,'t/ha/yr'),
                            ('net_loss',run.net,'t/ha/yr'),('outgoing',run.flux,'t/yr'),
                            ('capacity',run.tc,'t/yr'),('area',data.area,'ha')]:
        write_layer(destination/(name+'.tif'),data.grid,layer,data.site,unit)
    row,col=np.unravel_index(data.outlet,data.inside.shape)
    record=dict(site=data.site,source=data.source,area_ha=data.area.flat[data.outlet],
                source_ha=data.active.sum()*data.ha, missing_hillslope_ha=(data.hills & ~data.active).sum()*data.ha,
                outlet_row=row,outlet_col=col,routing='D8',TC0_t_yr=k,area_exponent=.7,
                channel_retention_pct=hold,**run.summary)
    pd.DataFrame([record]).to_csv(destination/'budget.csv',index=False)
