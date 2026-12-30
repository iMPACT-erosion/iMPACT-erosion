"""Paired R, K and LS experiments for the final iMPACT-Start lesson."""
from itertools import product
from functools import lru_cache
from types import SimpleNamespace

import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from rasterio.transform import xy

from . import erosivity, erodibility
from .catchment_maps import write_layer, export_button
from .spatial_interpolation import idw


def _rain(root, path):
    source = path if path else root / 'Case_studies' / 'Montefrio' / 'climate' / erosivity.SOURCES['Montefrio · example · 10 min'][1]
    return _rain_pair(root, path, source.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _rain_pair(root, path, modified):
    if path and {'R_BF', 'R_log'} <= set(pd.read_csv(path, nrows=0)):
        annual = pd.read_csv(path)
        keep = annual.usable.eq(True) & annual.observed.eq(annual.expected)
        table = annual.loc[keep].set_index('year')[['R_BF', 'R_log']]
        record = f'{path.parent.name} / {annual.source.iloc[0]}'
    else:
        site, record, minutes = erosivity.SOURCES['Montefrio · example · 10 min']
        print('Reading the 10-minute teaching record and matching storms for both energy equations…', flush=True)
        rain = erosivity.read_record(root / 'Case_studies' / site / 'climate' / record, minutes)
        events = erosivity.paired_energy(rain, minutes, erosivity.catalogue(rain, minutes))
        years = rain.groupby(rain.index.year)
        uncertain = events.loc[~events.bounded, 'start'].dt.year
        keep = (years.count() == years.size()) & ~years.size().index.isin(uncertain)
        use = events.loc[events.bounded & events.eligible]
        table = use.groupby(use.start.dt.year)[['EI30', 'EI30_log']].sum().reindex(
            keep.index[keep], fill_value=0.)
    values = table.to_numpy(float)
    if (table.empty or table.index.has_duplicates or not np.isfinite(values).all()
            or (values < 0).any() or (values.mean(axis=0) <= 0).any()):
        raise ValueError('Check both energy equations on the same complete years in Start 6.')
    return tuple(values.mean(axis=0)), record, ', '.join(map(str, table.index))


def _soil(folder, path, grid, mask):
    saved = path.with_name('calculation.csv') if path and path.suffix == '.xlsx' else None
    if saved and saved.exists() and {'K_nomograph', 'K_EPIC'} <= set(pd.read_csv(saved, nrows=0)):
        f = pd.read_csv(saved)
        source = saved.parent.name
    else:
        _, f = erodibility.read_samples(folder)
        # Start 7 defaults: no very fine sand and OM capped at 4%.
        M = f.silt * (100 - f.clay)
        f['K_nomograph'] = .1317/100 * (2.1e-4 * (12 - (1.724*f.OC).clip(upper=4)) * M**1.14
                                       + 3.25*(f.S-2) + 2.5*(f.Pclass-3))
        f['K_EPIC'] = erodibility.epic_k(f.sand, f.silt, f.clay, f.OC)
        source = 'Start 7 defaults (VFS=0, OM=min(4,1.724 OC))'
    points = f[['X', 'Y']].to_numpy(float)
    pair = f[['K_nomograph', 'K_EPIC']].to_numpy(float)
    if (len(f) < 4 or f.duplicated(['X', 'Y']).any() or not np.isfinite(points).all()
            or not np.isfinite(pair).all() or (pair < 0).any()):
        raise ValueError('Check the paired samples in Start 7.')
    centres = tuple(np.asarray(v) for v in xy(grid['transform'], *np.where(mask), offset='center'))
    layers = np.full((2,) + mask.shape, np.nan)
    for layer, values in zip(layers, pair.T):
        layer[mask] = idw(points, values, centres, power=2)
    return layers, f'{source} · {len(f)} sites · IDW²'


def prepare(root, run, selection, piecewise, quadratic):
    ls = np.stack([piecewise, quadratic])
    mask = run.maps.valid & (np.isfinite(ls) & (ls >= 0)).all(axis=0)
    if not mask.any():
        raise ValueError('No common hillslope cells.')
    rain, record, years = _rain(root, selection['rain'])
    soil, samples = _soil(root / 'Case_studies' / run.site, selection['soil'], run.maps.grid, mask)
    path = selection['ls']
    terrain = (path.parent.name if path and path.with_name('LS_quadratic.tif').exists()
               else 'Start 8 defaults · Dinf')
    transferred = run.site != 'Montefrio' and record.endswith('Example_10min_rainfall_data_2020_2024.xlsx')
    scenario = 'Hypothetical Montefrio rainfall on SantaCruz terrain' if transferred else 'Teaching record'
    meta = dict(site=run.site, scenario=scenario, record=record, years=years,
                soil=samples, terrain=terrain, C=run.C, P=run.P, management=run.record['CP_source'],
                area_ha=mask.sum()*run.maps.cell_ha)
    print(f'{run.site} | {scenario} | {meta["area_ha"]:.3f} ha in common')
    print(f'R · {record} | {years} | {rain[0]:.2f} vs {rain[1]:.2f}')
    print(f'K · {samples}\nLS · {terrain}\nFixed C = {run.C:.5f} and P = {run.P:.3f}')
    return SimpleNamespace(R=dict(zip(['Brown–Foster', 'Logarithmic'], rain)),
                           K=dict(zip(['Nomograph', 'EPIC'], soil)),
                           LS=dict(zip(['Piecewise', 'Quadratic'], ls)), mask=mask,
                           meta=meta, grid=run.maps.grid, ha=run.maps.cell_ha)


def summarise(data, models):
    keys = list(product(data.R, data.K, data.LS))
    rates = np.stack([models[key][data.mask] for key in keys])
    if not np.isfinite(rates).all() or (rates < 0).any() or (rates.sum(axis=1) <= 0).any():
        raise ValueError('Each model needs finite non-negative rates and a positive total.')
    table = pd.DataFrame(keys, columns=['R equation', 'K equation', 'S equation'],
                         index=[f'M{i+1}' for i in range(len(keys))])
    table['R'] = table['R equation'].map(data.R)
    table['mean_t_ha_yr'] = rates.mean(axis=1)
    table['total_t_yr'] = rates.sum(axis=1) * data.ha
    # Rank K × LS once per spatial pair. Positive uniform R, C, P preserve ties.
    weights = np.stack([(data.K[k]*data.LS[s])[data.mask] for _, k, s in keys])
    ranks = np.argsort(-weights, axis=1, kind='stable')
    return SimpleNamespace(data=data, table=table, rates=rates, ranks=ranks,
                           mean=rates.mean(axis=0), spread=np.ptp(rates, axis=0))


def score(lab, area, plan):
    if not 0 <= area <= 100:
        raise ValueError('Choose an area between 0 and 100%.')
    n = round(lab.rates.shape[1]*area/100)
    picks = np.zeros_like(lab.rates, dtype=bool)
    np.put_along_axis(picks, lab.ranks[:, :n], True, axis=1)
    if plan == 'Mean map':
        fixed = np.zeros_like(lab.mean, dtype=bool)
        fixed[np.argsort(-lab.mean, kind='stable')[:n]] = True
    else:
        fixed = picks[lab.table.index.get_loc(plan)]
    avoided = .5 * lab.rates[:, fixed].sum(axis=1)
    result = lab.table.copy()
    result['relocated_ha'] = (picks & ~fixed).sum(axis=1) * lab.data.ha
    result['avoided_t_yr'] = avoided * lab.data.ha
    result['reduction_pct'] = 100 * avoided / lab.rates.sum(axis=1)
    result['goal_met'] = result.reduction_pct >= 20 - 1e-10
    return result, picks.sum(axis=0), fixed


def _grid(lab, values):
    out = np.full(lab.data.mask.shape, np.nan)
    out[lab.data.mask] = values
    return out


def _draw(lab, area, plan):
    table, votes, fixed = score(lab, area, plan)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    for ax, values, title, cmap in [
            (axes[0,0], lab.mean, 'Mean of eight maps', 'YlOrRd'),
            (axes[0,1], lab.spread, 'Highest minus lowest estimate', 'magma'),
            (axes[1,0], votes, 'How many models prioritise this cell?', 'viridis')]:
        count = values is votes
        limit = 8 if count else max(.001, np.percentile(values, 98))
        im = ax.imshow(_grid(lab, values), interpolation='nearest', cmap=cmap, vmin=0, vmax=limit)
        ax.set_title(title)
        ax.set_axis_off()
        bar = fig.colorbar(im, ax=ax, shrink=.8, extend='neither' if count else 'max',
                           label='Models' if count else 't/ha/yr')
        if count:
            bar.set_ticks([0, 2, 4, 6, 8])
    ax = axes[1,1]
    bars = ax.barh(table.index, table.reduction_pct, color=np.where(table.goal_met, '#13756c', '#ba5424'))
    ax.invert_yaxis()
    ax.axvline(20, color='black', ls='--', lw=1.3)
    ax.set(title=f'One fixed plan · {plan}', xlabel='Gross loss avoided (%) · goal 20%',
           xlim=(0, max(26, table.reduction_pct.max()*1.25)))
    ax.bar_label(bars, fmt='%.1f', padding=3)
    plt.show()
    plt.close(fig)
    print(f'Treat {fixed.sum()*lab.data.ha:.3f} ha | All eight prioritise {(votes==8).sum()*lab.data.ha:.3f} ha'
          f' | Target met in {table.goal_met.sum()}/8 combinations')
    print(f'Avoided loss with that footprint: {table.avoided_t_yr.min():.2f} to {table.avoided_t_yr.max():.2f} t/yr')
    print('Hectares to relocate to match each priority map:')
    print(' | '.join(f'{key}: {value:.3f}' for key, value in table.relocated_ha.items()))


def save(destination, lab, area, plan):
    table, votes, fixed = score(lab, area, plan)
    destination.mkdir(parents=True, exist_ok=False)
    table.to_csv(destination/'models.csv', index_label='model')
    pd.DataFrame([dict(lab.data.meta, requested_pct=area, treated_ha=fixed.sum()*lab.data.ha,
                       plan=plan, cut_C_pct=50, goal_pct=20)]).to_csv(destination/'settings.csv', index=False)
    layers = dict(zip(table.index, lab.rates))
    layers.update(mean=lab.mean, spread=lab.spread, votes=votes, treated=fixed)
    for name, values in layers.items():
        unit = {'votes':'model count', 'treated':'0 or 1'}.get(name, 't/ha/yr')
        write_layer(destination/(name+'.tif'), lab.data.grid, _grid(lab, values), lab.data.meta['site'], unit)


def explore(root, lab):
    area = w.IntSlider(description='Area (%)', value=20, min=0, max=100, continuous_update=False)
    plan = w.Dropdown(description='Plan from', options=['Mean map', *lab.table.index])
    out = w.interactive_output(lambda **args: _draw(lab, **args), dict(area=area, plan=plan))
    display(w.HBox([area, plan]), out)
    export_button(root/'iMPACT-Start'/'results', lab.data.meta['site']+'_Ensemble',
                  lambda path: save(path, lab, area.value, plan.value))
    return area, plan
