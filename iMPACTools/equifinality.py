"""Western calibration and map comparisons for the eight Start 10 formulations."""
from types import SimpleNamespace

import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from .catchment_maps import write_layer
from .joint_monte_carlo import MODELS


def prepare(ensemble, points, source):
    """Preserve the original split. Do not copy eastern target values."""
    mask = ensemble.mask
    cells = np.full(mask.shape, -1, dtype=int)
    cells[mask] = np.arange(mask.sum())
    idx = cells[points.row.to_numpy(), points.col.to_numpy()]
    keep = idx >= 0
    sample = points.loc[keep, ['ID', 'X', 'Y', 'row', 'col', 'fit']].copy()
    west = sample.fit.to_numpy()
    if west.sum() < 2:
        raise ValueError('Too few shared western points. Try rebuilding the teaching example.')
    sample['target'] = points.loc[sample.index[west], 'target']
    potential = ensemble.rates / ensemble.meta['C']
    selected = potential[:, idx[keep]]
    if np.any((selected[:, west]**2).sum(axis=1) <= 0):
        raise ValueError('At least one formulation cannot identify C on these western points.')
    settings = dict(ensemble.meta, targets=source, west=int(west.sum()), east=int((~west).sum()),
                    excluded=int((~keep).sum()), objective='Western RMSE', split='Original Test 9 split at column quantile 0.70')
    settings['start10_C'] = settings.pop('C')
    print(f"Shared points: {west.sum()} west, {(~west).sum()} east | Excluded: {(~keep).sum()}")
    print(f"Original Start 10 C removed. P stays at {settings['P']:.4f}.")
    return SimpleNamespace(settings=settings, points=sample, west=west, potential=potential,
                           selected=selected, mask=mask, grid=ensemble.grid,
                           models=ensemble.table[['R equation','K equation','S equation','R']].copy())


def summary(data, fitted, initial):
    table = data.models.copy()
    table['C_fit'] = [fitted[m] for m in table.index]
    table['at_bound'] = table.C_fit.isin([0., 1.])
    table['R_times_C'] = table.R * table.C_fit
    x = data.selected[:, data.west]
    y = data.points.loc[data.points.fit, 'target'].to_numpy()
    pred = x * table.C_fit.to_numpy()[:, None]
    table['RMSE_initial'] = np.sqrt(np.mean((initial*x - y)**2, axis=1))
    table['RMSE_fit'] = np.sqrt(np.mean((pred - y)**2, axis=1))
    table['mean_map'] = data.potential.mean(axis=1) * table.C_fit
    return table


def accepted(table, tolerance):
    """Relative RMSE allowance plus a small numerical tolerance for raster storage."""
    best = table.RMSE_fit.min()
    limit = best*(1+tolerance/100)
    return limit, (table.RMSE_fit <= limit) | np.isclose(table.RMSE_fit, limit, rtol=1e-7, atol=1e-10)


def compare(data, table, a, b, tolerance, trial, refit):
    limit, keep = accepted(table, tolerance)
    i, j = table.index.get_loc(a), table.index.get_loc(b)
    c = table.C_fit.to_numpy() if refit else np.full(len(table), trial)
    maps = data.potential * c[:, None]
    diff = maps[j] - maps[i]
    west_pred = data.selected[:, data.west]*c[:, None]
    targets = data.points.loc[data.points.fit, 'target'].to_numpy()
    errors = np.sqrt(((west_pred-targets)**2).mean(axis=1))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    for k, colour in [(i, '#116f70'), (j, '#c15120')]:
        left.scatter(targets, west_pred[k], facecolors='none', edgecolors=colour,
                     s=85 if k == i else 24, label=f'{table.index[k]} · C {c[k]:.5f}')
    high = max(targets.max(), west_pred[[i,j]].max(), 1.e-6)*1.05
    left.plot([0, high], [0, high], '--', color='#69737c')
    left.set(xlim=(0, high), ylim=(0, high), xlabel='Western target (t/ha/yr)',
             ylabel='Prediction (t/ha/yr)', title='Same points and targets')
    left.legend(fontsize=9)
    grid = np.full(data.mask.shape, np.nan)
    grid[data.mask] = diff
    scale = max(.01, np.percentile(abs(diff), 98))
    image = right.imshow(grid, cmap='RdBu_r', vmin=-scale, vmax=scale, interpolation='nearest')
    right.set_title(f'{b} minus {a} · whole orchard footprint')
    right.set_axis_off()
    fig.colorbar(image, ax=right, label='Difference (t/ha/yr)', extend='both')
    plt.show()
    plt.close(fig)
    print(f'Current western RMSE · {a}: {errors[i]:.5f} | {b}: {errors[j]:.5f} t/ha/yr')
    print(f'Mean absolute map difference: {np.mean(abs(diff)):.5f} t/ha/yr')
    print(f'After separate fits · RMSE ≤ {limit:.5f}: {", ".join(table.index[keep])}')
    if not refit:
        print('The allowance always applies to the automatic fits, independently of the trial slider.')


def explore(data, table, initial):
    a = w.Dropdown(description='First', options=MODELS, value='M1')
    b = w.Dropdown(description='Second', options=MODELS, value='M5')
    refit = w.Checkbox(value=False, description='Use fitted C for each model')
    trial = w.FloatSlider(description='Shared C', value=initial, min=0, max=1, step=.001,
                          readout_format='.3f', continuous_update=False)
    tolerance = w.IntSlider(description='Allow (%)', value=5, min=0, max=100, continuous_update=False)
    w.dlink((refit, 'value'), (trial, 'disabled'))
    panel = w.interactive_output(lambda **args: compare(data, table, **args),
                                 dict(a=a, b=b, tolerance=tolerance, trial=trial, refit=refit))
    display(w.VBox([w.HBox([a,b]), w.HBox([trial,refit]), tolerance, panel]))
    return tolerance


def save(destination, data, table, initial, tolerance):
    limit, keep = accepted(table, tolerance)
    destination.mkdir(parents=True, exist_ok=False)
    table.assign(within_allowance=keep).to_csv(destination/'models.csv', index_label='model')
    settings = dict(data.settings, initial_C=initial, allowance_pct=tolerance, RMSE_limit=limit)
    pd.DataFrame([settings]).to_csv(destination/'settings.csv', index=False)
    points = data.points.copy()
    for i, key in enumerate(table.index):
        c = table.loc[key, 'C_fit']
        points[key] = data.selected[i]*c
        grid = np.full(data.mask.shape, np.nan)
        grid[data.mask] = data.potential[i]*c
        write_layer(destination/(key+'.tif'), data.grid, grid, settings['site'], 't/ha/yr')
    points.to_csv(destination/'points.csv', index=False)
