"""Compare fixed Explore 8 investments across the Explore 7 process formulations."""
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import joint_monte_carlo as joint, sediment_budget
from .catchment_maps import load_rusle_maps, read_aligned_maps
from .combined_processes import LAWS, NAMES
from .mitigation import NAMES as PACKAGES, COLORS
from .tillage_erosion import redistribution

METRICS = ['Gross', 'Positive net', 'Outlet']


def choices(root, source):
    enabled = w.Checkbox(value=True, description='Run the 16 formulations')
    display(enabled)
    menu = joint.choose(root, 'Montefrio')
    passes = w.IntSlider(description='Passes/yr', value=2, min=0, max=5)
    if source and (source/'processes'/'settings.csv').is_file():
        prior = pd.read_csv(source/'processes'/'settings.csv').iloc[0]
        passes.value = int(prior.before)
        paths = {p.name: p for _, p in menu.options if p}
        menu.value = paths.get(prior.ensemble)
        if prior.ensemble not in paths and prior.ensemble != 'Rebuilt Start 10':
            print('Previous ensemble unavailable. Rebuilding the teaching example.')
    display(passes)
    return enabled, menu, passes


def prepare(root, base, monthly, folder, passes):
    site = base.site
    path = root/'Case_studies'/site
    models = joint.load(root, site, load_rusle_maps(path), folder)
    network = sediment_budget.load(root, site, None)
    layers, grid = read_aligned_maps(path, {'dem': 'topo/dem_catchment.tif'})
    if any(grid[k] != base.grid[k] for k in ('crs', 'transform', 'height', 'width')):
        raise ValueError('Check alignment with the orchard DEM.')
    valid = base.valid & models.mask & network.hills
    if not valid.any():
        raise ValueError('No common hillslope cells.')
    network.active = valid
    network.gross = np.full(valid.shape, np.nan)
    dem = np.where(valid, layers['dem'], np.nan)
    ha = network.ha
    till = {}
    for law in LAWS:
        till[law] = redistribution(dem, np.sqrt(ha*10000), .15*1.5*passes, response=law)[valid]
        np.testing.assert_allclose(till[law].sum()*ha, 0, atol=1e-8)

    # Replace Start 10 C and P, retaining each model's historical R, K and LS.
    exposure = (monthly.R_trial @ monthly.C) / monthly.R0.sum()
    scale = exposure * base.P / (models.meta['C'] * models.meta['P'])
    climate = models.rates[:, valid[models.mask]] * scale
    print(f'Common hillslopes {valid.sum()*ha:.4f} ha · {passes} passes/yr')
    return network, models, climate, till


def evaluate(root, base, monthly, table, masks, folder, passes):
    network, models, climate, till = prepare(root, base, monthly, folder, passes)
    valid, ha = network.active, network.ha
    ratios = {'Untreated': 1.}
    for key in PACKAGES:
        ratios[key] = np.where(masks[key][valid], table.loc[key, 'ratio'], 1.)
        print(f'{key} · {(masks[key] & ~valid).sum()*ha:.4f} treated ha outside comparison')
    rows = []
    for model, rates in zip(joint.MODELS, climate):
        for key, ratio in ratios.items():
            network.gross[valid] = rates * ratio
            run = sediment_budget.route(network, capacity=20., retention=25)
            for law in LAWS:
                net = run.net[valid] + till[law]
                rows.append([model+' · '+law, key, run.summary['gross'],
                             np.maximum(net, 0).sum()*ha, run.summary['yield_t_yr'],
                             run.summary['deposition'], run.summary['channel_storage']])
    frame = pd.DataFrame(rows, columns=['model', 'strategy', *METRICS, 'Deposition', 'Storage'])
    settings = dict(ensemble=models.meta['ensemble'], passes=passes, common_ha=valid.sum()*ha,
                    TC0=20, storage_pct=25, depth_m=.15, density=1.5, travel_m=1.)
    return frame, settings, models.table


def benefits(frame, metric):
    totals = frame.pivot(index='model', columns='strategy', values=metric).loc[NAMES]
    return totals[PACKAGES].rsub(totals.Untreated, axis=0)


def studio(frame):
    def draw(metric, target):
        values = benefits(frame, metric)
        best = values.max(axis=1).to_numpy()[:, None]
        leaders = np.isclose(values, best, rtol=1e-9, atol=1e-8) & (best > 1e-8)
        fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
        for key, color, marker in zip(PACKAGES, COLORS, ['o', 's', '^']):
            ax.scatter(values[key], np.arange(len(values)), label=key, color=color,
                       marker=marker, alpha=.8)
        ax.axvline(target, color='#32495e', ls=':', label='Target')
        ax.set(yticks=np.arange(len(values)), yticklabels=values.index,
               xlabel=metric+' reduction (t/yr)')
        ax.invert_yaxis()
        ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(.5, 1))
        plt.show()
        plt.close(fig)
        display(pd.DataFrame({'Minimum t/yr': values.min(), 'Maximum t/yr': values.max(),
                              'First incl. ties': leaders.sum(axis=0),
                              'Meet target / 16': (values >= target-1e-8).sum()}).round(3))
        print('No positive winner in', int((best <= 1e-8).sum()), 'formulations.')
    metric = w.ToggleButtons(options=METRICS, value='Positive net')
    target = w.BoundedFloatText(description='Target t/yr', value=60., min=0., max=1e8)
    display(metric, target, w.interactive_output(draw, dict(metric=metric, target=target)))
    return metric, target


def save(destination, result):
    frame, settings, formulas = result
    directory = destination/'processes'
    directory.mkdir()
    frame.to_csv(directory/'totals_t_yr.csv', index=False)
    pd.DataFrame([settings]).to_csv(directory/'settings.csv', index=False)
    formulas.to_csv(directory/'formulations.csv', index_label='model')
    pd.concat({k: benefits(frame, k) for k in METRICS}, names=['metric', 'model']).to_csv(
        directory/'avoided_t_yr.csv')
