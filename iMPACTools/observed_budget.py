"""Link Start 11 sediment budgets to Test 4 field observations."""
from types import SimpleNamespace

import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from IPython.display import display

from . import sediment_budget as budget
from .catchment_maps import read_aligned_maps
from .observed_erosion import neighbours


LAYERS = dict(Gross='gross.tif', Deposition='deposition.tif', Water='net_loss.tif',
              Tillage='tillage_net.tif', Combined='combined_net.tif')
MODELS = ['Gross', 'Water', 'Tillage', 'Combined']


def choose_run(root, site):
    results = root / 'iMPACT-Start' / 'results'
    options = []
    for path in sorted(results.glob(site.site + '_Sediment_*'), reverse=True):
        if all((path / name).is_file() for name in [*LAYERS.values(), 'budget.csv']):
            options.append((path.name, path))
    options.append(('Rebuild Start 11 defaults · Start 5 reference', None))
    menu = w.Dropdown(options=options, description='Start 11', layout=w.Layout(width='90%'))
    display(menu)
    return menu


def sample_run(root, site, data, path):
    if path is None:
        grid = budget.load(root, site.site, None)
        run = budget.route(grid, 20, 25)
        tillage = budget.load_tillage(grid, None)
        combined = np.where(grid.active, run.net + tillage, np.nan)
        info = dict(run='Rebuilt reference', TC0_t_yr=20, channel_retention_pct=25,
                    yield_t_yr=run.summary['yield_t_yr'])
    else:
        info = pd.read_csv(path / 'budget.csv').iloc[0].to_dict()
        if info['site'] != site.site:
            raise ValueError('Choose a Start 11 run for this orchard.')
        info['run'] = path.name
        files = {'DEM': 'topo/dem_catchment.tif'}
        for key, name in LAYERS.items():
            files[key] = (path / name).resolve()
            with rasterio.open(files[key]) as src:
                tags = src.tags()
                if tags.get('case_study') != site.site or tags.get('units') != 't/ha/yr':
                    raise ValueError(f'Check the orchard and units of {name}.')
        maps, _ = read_aligned_maps(root / 'Case_studies' / site.site, files)
        grid = SimpleNamespace(gross=maps['Gross'])
        run = SimpleNamespace(net=maps['Water'], deposition=maps['Deposition'])
        tillage, combined = maps['Tillage'], maps['Combined']
    valid = np.isfinite(combined)
    for expected in [grid.gross - run.deposition, combined - tillage]:
        if not np.allclose(run.net[valid], expected[valid], rtol=1e-5, atol=1e-3):
            raise ValueError('Inconsistent Start 11 layers. Export the whole experiment again.')
    pairs = budget.field_pairs(grid, run, tillage, combined, data, 0)
    pairs = pairs.dropna(subset=[*MODELS, 'Deposition'])
    print(f"{info['run']} | TC₀ {info['TC0_t_yr']:g} t/yr | Channel storage "
          f"{info['channel_retention_pct']:g}% | Outlet {info['yield_t_yr']:.2f} t/yr")
    print(f'{len(pairs)} of {len(data)} selected observations on common cells.')
    return pairs.reset_index(drop=True), info


def diagnose(site, pairs, source, moran, k_control):
    options = [('Unverified', 0)]
    if source in ('Pu', 'Cs'):
        options += [('Assume Z > 0 means loss', 1), ('Assume Z > 0 means gain', -1)]
    sign = w.Dropdown(description='Z sign', options=options)
    model = w.ToggleButtons(options=MODELS, value='Combined')
    state = dict(sign=sign, model=model)
    if pairs.empty:
        print('No overlapping observations. Try relaxing the D8 limit or changing the run.')
        return state
    point = w.Dropdown(description='Core / site', options=[(str(v), i) for i, v in enumerate(pairs.ID)])
    state['point'] = point

    def draw(convention, selected, index, count):
        frame = pairs.copy()
        summary = pd.DataFrame(index=MODELS)
        summary.index.name = 'Model'
        summary['n'] = len(frame)
        if len(frame) > 1:
            summary['rho_raw_Z'] = frame[MODELS].rank().corrwith(frame.Z.rank())
        variable = selected
        y = frame.Z
        if convention:
            y = frame['Assumed_FRN'] = convention * frame.Z
            errors = frame[MODELS].sub(y, axis=0)
            summary['Bias'] = errors.mean()
            summary['MAE'] = errors.abs().mean()
            summary['RMSE'] = (errors.pow(2).mean())**.5
            if len(frame) >= 3:
                k = min(count, len(frame)-2)
                weights = neighbours(frame, k)
                summary['k'] = k
                summary['Moran_I_error'] = [moran(a, weights) if np.ptp(a) else np.nan
                                            for a in errors.to_numpy().T]
            frame['Error'] = errors[selected]
            variable = 'Error'
            delta = frame['Delta_abs_error'] = errors.Combined.abs() - errors.Water.abs()
            if len(frame) > 1:
                without = (delta.sum() - delta.iloc[index]) / (len(frame)-1)
                print(f'ΔMAE (combined − water) {delta.mean():+.2f} | '
                      f'Without ID {frame.ID.iloc[index]} {without:+.2f} t/ha/yr')
        state.update(pairs=frame, summary=summary.reset_index())
        display(state['summary'].round(3))
        fig, (ax, scatter) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
        ax.imshow(np.where(site.inside, 1., np.nan), cmap='Greys', vmin=0, vmax=6)
        bound = max(1e-9, frame[variable].abs().max())
        dots = ax.scatter(frame.col, frame.row, c=frame[variable], cmap='RdBu_r',
                          vmin=-bound, vmax=bound, s=46, edgecolors='#223333', linewidths=.5)
        ax.set_axis_off()
        ax.set_title(f'{source} · {selected} · {variable} (t/ha/yr)')
        fig.colorbar(dots, ax=ax, orientation='horizontal', shrink=.75)
        scatter.scatter(y, frame[selected], color='#146a70')
        if convention:
            limits = [min(y.min(), frame[selected].min()), max(y.max(), frame[selected].max())]
            scatter.plot(limits, limits, '--', color='grey')
            scatter.set_aspect('equal', adjustable='box')
        scatter.set(xlabel='Assumed FRN (t/ha/yr)' if convention else 'Recorded Z',
                    ylabel=selected + ' (t/ha/yr)', title=f'Selected ID {frame.ID.iloc[index]}')
        for panel, x, z in [(ax, frame.col, frame.row), (scatter, y, frame[selected])]:
            panel.scatter(x.iloc[index], z.iloc[index], s=150, facecolors='none',
                          edgecolors='#9232c9', linewidths=2)
        plt.show()
        plt.close(fig)
        display(frame.iloc[[index]].round(3))

    out = w.interactive_output(draw, dict(convention=sign, selected=model, index=point, count=k_control))
    display(w.VBox([model, w.HBox([sign, point]), out]))
    return state
