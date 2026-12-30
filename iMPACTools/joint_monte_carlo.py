"""Paired Monte Carlo experiments across the eight Start 10 formulations."""
from itertools import product
from types import SimpleNamespace

import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import multimodel, structural, uncertainty
from .catchment_maps import read_aligned_maps, export_button, write_layer

MODELS = [f'M{i}' for i in range(1, 9)]


def choose(root, site):
    folders = sorted((root/'iMPACT-Start'/'results').glob(site+'_Ensemble_*'), reverse=True)
    options = [(p.name, p) for p in folders if (p/'settings.csv').is_file()]
    menu = w.Dropdown(description='Start 10', options=options + [('Rebuild teaching example', None)],
                      layout=w.Layout(width='95%'))
    display(menu)
    return menu


def load(root, site, maps, folder=None):
    if folder is None:
        run = SimpleNamespace(site=site, maps=maps, C=.20, P=1., record={'CP_source':'Manual'})
        pair = structural.paired_ls(root, run, None)
        data = multimodel.prepare(root, run, dict(rain=None, soil=None, ls=None), *pair)
        models = {(r, k, s): data.R[r]*data.K[k]*data.LS[s]*run.C*run.P
                  for r, k, s in product(data.R, data.K, data.LS)}
        lab = multimodel.summarise(data, models)
        table, _, fixed = multimodel.score(lab, 20, 'Mean map')
        mask, rates = data.mask, lab.rates
        meta = dict(data.meta, plan='Mean map', cut_C_pct=50, requested_pct=20,
                    treated_ha=fixed.sum()*maps.cell_ha, ensemble='Rebuilt Start 10')
    else:
        meta = pd.read_csv(folder/'settings.csv').iloc[0].to_dict()
        if meta['site'] != site:
            raise ValueError('Select a Start 10 export for the current orchard.')
        meta['ensemble'] = folder.name
        table = pd.read_csv(folder/'models.csv', index_col='model').loc[MODELS]
        files = {m: (folder/f'{m}.tif').resolve() for m in MODELS + ['treated']}
        layers, _ = read_aligned_maps(root/'Case_studies'/site, dict(dem='topo/dem_catchment.tif', **files))
        mask = np.isfinite(layers['treated'])
        if (not mask.any() or not np.isin(layers['treated'][mask], [0, 1]).all()
                or any(not np.array_equal(mask, np.isfinite(layers[m])) for m in MODELS)):
            raise ValueError('The eight maps and the treatment mask must share valid cells.')
        rates = np.stack([layers[m][mask] for m in MODELS])
        fixed = layers['treated'][mask].astype(bool)
    if (rates.shape[0] != 8 or not np.isfinite(rates).all() or (rates < 0).any()
            or not (rates.sum(axis=1) > 0).all() or len(table) != 8
            or not np.allclose(rates.sum(axis=1)*maps.cell_ha, table.total_t_yr)
            or not np.isclose(mask.sum()*maps.cell_ha, meta['area_ha'])
            or not np.isclose(fixed.sum()*maps.cell_ha, meta['treated_ha'])
            or not 0 < meta['C'] <= 1 or not 0 < meta['P'] <= 1):
        raise ValueError('Check Start 10 rates, areas and factor settings.')
    avoided = rates[:, fixed].sum(axis=1)*maps.cell_ha*meta['cut_C_pct']/100
    if not np.allclose(avoided, table.avoided_t_yr):
        raise ValueError('The footprint does not reproduce the saved Start 10 plan.')
    cols = ['R equation', 'K equation', 'S equation', 'R', 'mean_t_ha_yr', 'reduction_pct']
    print(f"{site} · {meta['ensemble']} | {meta['scenario']} | {meta['area_ha']:.3f} ha")
    print(f"Rainfall: {meta['record']} · {meta['years']} | C = {meta['C']:.4f}, P = {meta['P']:.4f}")
    print(f"Plan: {meta['plan']} · {meta['treated_ha']:.3f} ha · C cut by {meta['cut_C_pct']:g}%")
    return SimpleNamespace(meta=meta, grid=maps.grid, mask=mask, rates=rates, fixed=fixed,
                           table=table[cols].copy(), avoided=avoided)


def variance_parts(y):
    """Balanced two-way population variance on the actual model × draw grid."""
    grand = y.mean()
    model = y.mean(axis=1, keepdims=True) - grand
    draw = y.mean(axis=0, keepdims=True) - grand
    residual = y - grand - model - draw
    components = np.array([np.mean(v**2) for v in (model, draw, residual)])
    components[components < np.finfo(float).eps**2 * max(1., grand**2)*100] = 0.
    if not np.isclose(components.sum(), y.var()):
        raise ArithmeticError('Variance components do not close.')
    return components


def simulate(data, n=5000, seed=42, distribution='Uniform', threshold=70, model='M1',
             R=20, K_scale=15, LS_scale=10, C=50, P=20):
    centre = np.array([1., 1., 1., data.meta['C'], data.meta['P']])
    bounds = uncertainty.get_ranges([R, K_scale, LS_scale, C, P], centre)
    bounds[3] = (bounds[3][0], min(1., bounds[3][1]))
    draws = uncertainty.draw_inputs(n, distribution, seed, bounds, centre)
    ratio = (draws.to_numpy()/centre).prod(axis=1)
    draws = draws.rename(columns={'R':'R_scale'})
    draws['ratio'] = ratio
    base = data.rates.mean(axis=1)
    y = base[:, None] * ratio
    parts = variance_parts(y)
    chosen = MODELS.index(model)
    summary = data.table.copy()
    summary[['p05', 'median', 'p95']] = np.percentile(y, [5, 50, 95], axis=1).T
    summary['exceed_pct'] = 100*(y > threshold).mean(axis=1)
    summary['mean_avoided_t_yr'] = data.avoided*ratio.mean()
    risk = np.stack([uncertainty.probability_map(layer, ratio, threshold) for layer in data.rates])
    return SimpleNamespace(y=y, base=base, chosen=chosen, parts=parts, summary=summary,
                           draws=draws, bounds=bounds, risk=risk, threshold=threshold)


def _plot(data, sim):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    intervals, bars, pooled, spread = axes.ravel()
    for i, row in enumerate(sim.summary.itertuples()):
        color = '#b5521d' if i == sim.chosen else '#17656d'
        intervals.plot([row.p05, row.p95], [i, i], lw=4, color=color)
        intervals.scatter(row.median, i, c=color, edgecolor='white', zorder=3)
    intervals.axvline(sim.threshold, ls='--', color='#36384c')
    intervals.set(yticks=range(8), yticklabels=MODELS, xlabel='Area mean (t/ha/yr)',
                  title='Median and central 90% by formulation')
    intervals.invert_yaxis()
    shares = 100*sim.parts/sim.parts.sum() if sim.parts.sum() else np.zeros(3)
    b = bars.barh(['Equations', 'Parameters', 'Interaction'], shares,
                  color=['#405579', '#13756c', '#ce6c32'])
    bars.bar_label(b, fmt='%.1f%%', padding=4)
    bars.set(xlim=(0, 120), xticks=[0, 25, 50, 75, 100], xlabel='Share of joint variance (%)',
             title='Variation in the area mean' if sim.parts.sum() else 'No variation')
    bars.invert_yaxis()
    for ax, values, title, label in [
            (pooled, sim.risk.mean(axis=0), 'Cell exceedance · all eight', '% of model–draw pairs'),
            (spread, np.ptp(sim.risk, axis=0), 'Cell exceedance · max minus min', 'Percentage points')]:
        grid = np.full(data.mask.shape, np.nan)
        grid[data.mask] = values
        im = ax.imshow(grid, cmap='YlOrRd' if ax is pooled else 'viridis',
                       vmin=0, vmax=100, interpolation='nearest')
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, label=label, shrink=.8)
    plt.show()
    plt.close(fig)
    j = sim.chosen
    cases = [('Parameters · '+MODELS[j], sim.y[j]), ('Equations · inputs fixed', sim.base),
             ('Joint · eight × draws', sim.y.ravel())]
    rows = []
    for label, v in cases:
        rows.append([label, *np.percentile(v, [5, 50, 95]), 100*(v > sim.threshold).mean()])
    print(f'Area mean (t/ha/yr) | Strictly above {sim.threshold:g} t/ha/yr')
    display(pd.DataFrame(rows, columns=['Experiment','P05','Median','P95','Above (%)']).set_index('Experiment').round(2))
    paired = (sim.y > sim.threshold).mean(axis=0)
    print(f'Monte Carlo SE of joint exceedance: {100*paired.std(ddof=1)/np.sqrt(len(paired)):.2f} percentage points')
    saved = data.avoided[:, None]*sim.draws.ratio.to_numpy()
    print(f'Fixed plan · middle 90% avoided: {np.percentile(saved,5):.1f}–{np.percentile(saved,95):.1f} t/yr')
    print(f"At least 20% reduction: {(data.table.reduction_pct >= 20-1e-10).sum()}/8 formulations for every draw.")


def save(destination, data, settings):
    sim = simulate(data, **settings)
    destination.mkdir(parents=True, exist_ok=False)
    sim.summary.to_csv(destination/'models.csv', index_label='model')
    sim.draws.join(pd.DataFrame(sim.y.T, columns=MODELS)).to_csv(destination/'draws.csv', index_label='draw')
    record = dict(data.meta, n=settings['n'], distribution=settings['distribution'],
                  seed=settings['seed'], threshold=settings['threshold'], focus=settings['model'])
    for name, (lo, hi) in zip(['R_scale','K_scale','LS_scale','C','P'], sim.bounds):
        record[name+'_low'], record[name+'_high'] = lo, hi
    record.update(zip(['var_equations','var_parameters','var_interaction'], sim.parts))
    pd.DataFrame([record]).to_csv(destination/'settings.csv', index=False)
    for name, values, units in [('exceedance', sim.risk.mean(axis=0), 'percent'),
                                ('disagreement', np.ptp(sim.risk, axis=0), 'percentage points')]:
        grid = np.full(data.mask.shape, np.nan)
        grid[data.mask] = values
        write_layer(destination/(name+'.tif'), data.grid, grid, data.meta['site'], units)


def explore(root, data):
    controls = dict(model=w.Dropdown(description='Focus', options=MODELS),
                    n=w.Dropdown(description='Draws', options=[100, 500, 1000, 5000, 10000], value=5000),
                    seed=uncertainty.slider('Seed', 42, 100, 1),
                    threshold=uncertainty.slider('Threshold', 70, 300, 1),
                    distribution=w.ToggleButtons(options=['Uniform','Triangular']))
    defaults = [20, 15, 10, 50, 20]
    for key, label, value in zip(uncertainty.names, ['R ±%', 'K ±%', 'LS ±%', 'C ±%', 'P −%'], defaults):
        controls[key] = uncertainty.slider(label, value, 80)
    buttons = []
    def preset(values):
        for key, value in zip(uncertainty.names, values):
            controls[key].value = value
    for label, values in [('Fix inputs', [0]*5), ('Only C varies', [0,0,0,50,0]), ('Reset ranges', defaults)]:
        button = w.Button(description=label)
        button.on_click(lambda _, v=values: preset(v))
        buttons.append(button)
    panel = w.interactive_output(lambda **args: _plot(data, simulate(data, **args)), controls)
    rows = [w.HBox([controls[a], controls[b]]) for a, b in [
        ('model','n'), ('seed','threshold'), ('R','K_scale'), ('LS_scale','C')]]
    display(w.VBox([controls['distribution'], *rows, controls['P'], w.HBox(buttons), panel]))
    export_button(root/'iMPACT-Test'/'results', data.meta['site']+'_JointMC',
                  lambda path: save(path, data, {k: v.value for k,v in controls.items()}))
    return controls
