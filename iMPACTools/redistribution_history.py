"""Annual water routing and signed tillage scenarios for Test 5."""
from copy import copy
from types import SimpleNamespace

import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import sediment_budget as budget
from .catchment_maps import write_layer
from .observed_erosion import load_site


def route_years(root, site, result, pattern, capacity=20., storage=25):
    """Route each retained year independently. Keep the original Start 11 network."""
    if not result or site != result['settings']['site']:
        raise ValueError('Select a period with eligible years and rerun the cover experiment.')
    network = budget.load(root, site, None)
    if not np.array_equal(np.isfinite(pattern), network.active):
        raise ValueError('Use the same hillslope mask as Start 11.')
    table = result['table'].copy()
    water, records = [], []
    for year, row in table.iterrows():
        annual = copy(network)
        annual.gross = pattern * row.R_proxy * row.C
        run = budget.route(annual, capacity, storage)
        water.append(np.where(network.active, run.net, np.nan))
        records.append(run.summary)
    audit = pd.DataFrame(records, index=table.index)
    np.testing.assert_allclose(audit.gross, table.scenario * network.active.sum() * network.ha)
    per_pass = budget.load_tillage(network, None) / 2
    assert np.isclose(np.nansum(per_pass) * network.ha, 0)
    return SimpleNamespace(table=table, settings=result['settings'].copy(), audit=audit,
                           water=np.stack(water), per_pass=per_pass, network=network,
                           capacity=capacity, storage=storage)


def locations(series):
    active = series.network.active
    per_pass = np.where(active, series.per_pass, np.nan)
    options = []
    for label, idx in [('Greatest tillage loss', np.nanargmax(per_pass)),
                       ('Greatest tillage gain', np.nanargmin(per_pass)),
                       ('Greatest water loss (mean)', np.nanargmax(series.water.mean(axis=0)))]:
        row, col = np.unravel_index(idx, active.shape)
        options.append((label, (int(row), int(col))))
    cores = tracer_locations(series.network.folder, active)
    for p in cores.itertuples():
        options.append((f'{p.source} · ID {p.ID}', (int(p.row), int(p.col))))
    return options, cores


def tracer_locations(folder, active):
    frames = []
    for source, points in load_site(folder).tables.items():
        if source not in ('Pu', 'Cs'):
            continue
        valid = active[points.row.to_numpy(), points.col.to_numpy()]
        frame = points.loc[valid, ['ID', 'row', 'col', 'Z']].copy()
        frame['source'] = source
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def experiment(series, schedule):
    options, cores = locations(series)
    cfg = series.settings
    def passes(label, default):
        return w.IntSlider(description=label, min=0, max=6, value=default, continuous_update=False)
    before, after = passes('Before', 2), passes('After', 0)
    start = w.IntSlider(description='Change year', min=cfg['first'], max=cfg['last']+1,
                        value=min(cfg['last']+1, max(cfg['first'], cfg['change_year'])),
                        continuous_update=False)
    point = w.Dropdown(description='Location', options=[(label,i) for i,(label,_) in enumerate(options)],
                       layout=w.Layout(width='370px'))
    view = w.ToggleButtons(options=['Inspected year', 'Annual mean', 'Cumulative'], value='Annual mean')
    state = dict(controls=(before, after, start, point, view))
    years = series.table.index.to_numpy()
    full = np.arange(cfg['first'], cfg['last']+1)
    active = series.network.active
    unit = np.where(active, series.per_pass, np.nan)
    selected = list(years).index(cfg['selected_year'])

    def draw(old, new, change, index, mode):
        state.pop('settings', None)
        counts = np.asarray(schedule(years, change, old, new))
        tillage = counts[:, None, None] * unit
        total = series.water + tillage
        label, (r, c) = options[index]
        local = pd.DataFrame(dict(passes=counts, water=series.water[:,r,c],
                                  tillage=tillage[:,r,c], combined=total[:,r,c],
                                  unchanged_passes=series.water[:,r,c]+old*unit[r,c]), index=years)
        local['cumulative'] = local.combined.cumsum()
        local['avoided_net_loss'] = local.unchanged_passes - local.combined
        mass = series.audit.copy()
        mass['passes'] = counts
        mass['tillage_moved_full_DEM_t_yr'] = counts * np.nansum(
            np.maximum(series.per_pass, 0)) * series.network.ha
        layers = dict(water=series.water, tillage=tillage, combined=total)
        means = {k:v.mean(axis=0) for k,v in layers.items()}
        sums = {k:v.sum(axis=0) for k,v in layers.items()}
        maps = {'Cumulative': sums, 'Annual mean': means,
                'Inspected year': {k:v[selected] for k,v in layers.items()}}[mode]
        pairs = cores.copy()
        for name, layer in means.items():
            pairs[name + '_mean'] = layer[pairs.row.to_numpy(), pairs.col.to_numpy()]
        print(f"{label} · row {r}, column {c} | {len(years)} retained years | "
              f"Inspect {cfg['selected_year']} | {old} → {new} passes/yr from {change}")
        fig = plt.figure(figsize=(11, 8.6), layout='constrained')
        grid = fig.add_gridspec(3, 3, height_ratios=[1, 1.15, .85])
        ax = fig.add_subplot(grid[0,:2])
        cum = fig.add_subplot(grid[0,2])
        yearly = local.reindex(full)
        for key, color in [('water','#2479ae'), ('tillage','#c37730'), ('combined','#14674e')]:
            ax.plot(full, yearly[key], 'o-', color=color, ms=4, label=key.title())
        cum.plot(full, yearly.unchanged_passes.cumsum(), 'o--', ms=3, color='grey', label='Keep old passes')
        cum.plot(full, yearly.cumulative, 'o-', ms=3, color='#14674e', label='Change passes')
        basin = fig.add_subplot(grid[2,:])
        basin.bar(years-.19, mass.gross, width=.38, color='#2479ae', label='Gross water loss · source cells')
        basin.bar(years+.19, mass.tillage_moved_full_DEM_t_yr, width=.38, color='#c37730',
                  label='Tillage moved · full DEM')
        basin.plot(full, mass.yield_t_yr.reindex(full), 'o-', ms=3, color='#442869', label='Outlet yield')
        basin.set(ylabel='t/yr', title='Orchard history · separate quantities')
        for panel in [ax,cum,basin]:
            panel.axhline(0, color='black', lw=.6)
            for gap in set(full)-set(years):
                panel.axvspan(gap-.5,gap+.5,color='#e2e6e9',zorder=0)
            for date,color in [(cfg['change_year'],'#14674e'), (change,'#c37730')]:
                if date in full:
                    panel.axvline(date-.5, color=color, ls='--', lw=1)
            panel.set_xticks(full[::max(1,len(full)//5)])
            panel.set_xlim(full[0]-.6,full[-1]+.6)
            panel.legend(fontsize=8, ncol=2)
        ax.set(title='Selected cell · annual net loss', ylabel='t/ha/yr')
        cum.set(title='Cumulative net loss', ylabel='t/ha')
        bound = max(1., np.nanpercentile(np.abs(list(maps.values())), 98))
        axes = []
        for j, (name, layer) in enumerate(maps.items()):
            panel = fig.add_subplot(grid[1,j])
            axes.append(panel)
            im = panel.imshow(layer, cmap='RdBu_r', vmin=-bound, vmax=bound, interpolation='nearest')
            panel.scatter(c,r,s=85,facecolors='none',edgecolors='black',linewidths=1.6)
            panel.set_title(name.title())
            panel.set_axis_off()
        fig.colorbar(im,ax=axes,shrink=.8,extend='both',label='t/ha' if mode=='Cumulative' else 't/ha/yr')
        plt.show()
        plt.close(fig)
        print(f"At this cell · cumulative net loss {local.combined.sum():+.2f} t/ha | "
              f"Keeping old passes minus changing passes {local.avoided_net_loss.sum():+.2f} t/ha")
        print(f"Whole DEM · tillage moved {mass.tillage_moved_full_DEM_t_yr.sum():,.1f} t | "
              f"Water delivered at outlet {mass.yield_t_yr.sum():,.1f} t of sediment")
        state.update(local=local, mass=mass, means=means, sums=sums, pairs=pairs,
                     settings=dict(passes_before=old, passes_after=new, tillage_change=change,
                                   location=label, row=r, col=c, TC0_t_yr=series.capacity,
                                   channel_retention_pct=series.storage))

    out = w.interactive_output(draw, dict(old=before,new=after,change=start,index=point,mode=view))
    display(w.VBox([w.HBox([before,after]),start,point,view,out]))
    return state


def save(destination, series, state):
    folder = destination / 'redistribution'
    folder.mkdir()
    for key, unit in [('means','t/ha/yr'),('sums','t/ha')]:
        for name, layer in state[key].items():
            write_layer(folder / f'{name}_{key}.tif', series.network.grid, layer, series.network.site, unit)
    for name in ['local','mass']:
        state[name].to_csv(folder / f'{name}.csv', index_label='year')
    state['pairs'].to_csv(folder / 'FRN_means.csv', index=False)
