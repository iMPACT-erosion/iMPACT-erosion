"""Compare PAWN across paired RUSLE formulations without pooling their draws."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import joint_monte_carlo as joint
from .catchment_maps import export_button

FACTORS = ['R', 'K', 'LS', 'C', 'P']
INPUTS = ['R_scale', 'K_scale', 'LS_scale', 'C', 'P']
EQUATIONS = ['R equation', 'K equation', 'S equation']


def choose(root, site):
    options = []
    for section, pattern in [('Test', 'JointMC'), ('Start', 'Ensemble')]:
        folders = (root/f'iMPACT-{section}'/'results').glob(f'{site}_{pattern}_*')
        options.extend((p.name, p) for p in sorted(folders, reverse=True)
                       if (p/'settings.csv').is_file() and (p/'models.csv').is_file())
    menu = w.Dropdown(options=options + [('Rebuild Start 10 and Test 7 defaults', None)],
                      description='Source', layout=w.Layout(width='95%'))
    display(menu)
    return menu


def load(root, site, maps, folder):
    if folder is not None and '_JointMC_' in folder.name:
        meta = pd.read_csv(folder/'settings.csv').iloc[0].to_dict()
        if meta['site'] != site:
            raise ValueError('Select a Test 7 run for this site.')
        frame = pd.read_csv(folder/'draws.csv', float_precision='round_trip')
        table = pd.read_csv(folder/'models.csv', index_col='model').loc[joint.MODELS]
        if len(frame) != meta['n'] or frame.draw.duplicated().any():
            raise ValueError('Check the number and order of shared Test 7 draws.')
        y = frame[joint.MODELS].to_numpy().T
    else:
        data = joint.load(root, site, maps, folder)
        sim = joint.simulate(data)
        meta = dict(data.meta, n=5000, seed=42, distribution='Uniform', threshold=70)
        for key, (lo, hi) in zip(INPUTS, sim.bounds):
            meta[key+'_low'], meta[key+'_high'] = lo, hi
        frame, y, table = sim.draws, sim.y, data.table
    table = table[EQUATIONS + ['R', 'mean_t_ha_yr']].copy()
    x = frame[INPUTS].to_numpy(float)
    ref = table.mean_t_ha_yr.to_numpy()
    ratio = x.prod(axis=1)/(meta['C']*meta['P'])
    if (len(table) != 8 or table.duplicated(EQUATIONS).any()
            or not table[EQUATIONS].nunique().eq(2).all() or len(x) < 100
            or not np.isfinite(x).all() or (x <= 0).any() or (x[:, 3:] > 1).any()
            or not np.isfinite(y).all() or (y <= 0).any()
            or not np.allclose(y, ref[:, None]*ratio, rtol=1e-5, atol=0)):
        raise ValueError('Expected eight positive, paired Test 7 outputs on the same input draws.')
    meta['source'] = folder.name if folder else 'Rebuilt teaching example'
    print(f"{site} · {meta['scenario']} | {meta['source']}")
    print(f"{len(x)} paired draws · {meta['distribution']} · seed {meta['seed']}")
    print('Input bounds:', ' | '.join(f"{key} {meta[key+'_low']:g}–{meta[key+'_high']:g}" for key in INPUTS))
    return SimpleNamespace(meta=meta, table=table, x=x, y=y)


def switches(table, y, threshold):
    """Match formulations on two equation choices and change the third."""
    rows = []
    for key in EQUATIONS:
        others = [col for col in EQUATIONS if col != key]
        for _, pair in table.groupby(others, sort=False):
            a, b = pair.index
            u, v = y[table.index.get_loc(a)], y[table.index.get_loc(b)]
            rows.append(dict(switch=key, pair=f'{a} → {b}', change_t_ha_yr=(v-u).mean(),
                             changed_pct=100*np.mean((v > threshold) != (u > threshold))))
    return pd.DataFrame(rows)


def compare(data, scorer, n, bins, threshold, shrink=100, repeats=30):
    """Use the same SAFE seed, row order and conditioning groups for every model."""
    x = data.x[:n].copy()
    y = data.y[:, :n].copy()
    if shrink != 100:
        # Keep each row's relative position within the original C range.
        c0 = data.meta['C']
        new = c0 + (x[:, 3] - c0)*shrink/100
        y *= new / x[:, 3]
        x[:, 3] = new
    active = np.ptp(x, axis=0) > 0
    names = [name for name, keep in zip(FACTORS, active) if keep]
    rows = []
    for kind, outputs in [('Mean', y), ('Above', (y > threshold).astype(float))]:
        for model, values in zip(joint.MODELS, outputs):
            scores = pd.DataFrame(np.nan, index=FACTORS+['Dummy'], columns=['p05','PAWN','p95'])
            if names and np.ptp(values) > 0:
                valid = scorer(x[:, active], values.copy(), bins=bins, repeats=repeats,
                               seed=int(data.meta['seed']), factor_labels=names)
                scores.loc[valid.index] = valid
            scores.index.name = 'factor'
            rows.append(scores.reset_index().assign(model=model, output=kind))
    results = pd.concat(rows, ignore_index=True)
    table = data.table.assign(sample_mean=y.mean(axis=1), exceed_pct=100*(y > threshold).mean(axis=1))
    settings = dict(data.meta, analysed_draws=len(x), groups=bins, resamples=repeats,
                    analysis_threshold=threshold, C_range_retained_pct=shrink)
    return SimpleNamespace(scores=results, settings=settings, table=table,
                           switches=switches(table, y, threshold), x=x, y=y)


def matrix(run, kind):
    scores = run.scores.loc[run.scores.output == kind]
    return scores.pivot(index='model', columns='factor', values='PAWN').loc[joint.MODELS, FACTORS+['Dummy']]


def show(run):
    mean, event = matrix(run, 'Mean'), matrix(run, 'Above')
    ceiling = max(.1, mean.max().max(), event.max().max())
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    for ax, frame, title in zip(axes, [mean, event],
                                ['Area mean loss', f"Above {run.settings['analysis_threshold']:g} t/ha/yr"]):
        im = ax.imshow(frame, vmin=0, vmax=ceiling, cmap='Blues', aspect='auto')
        ax.set(xticks=range(6), xticklabels=frame.columns, yticks=range(8),
               yticklabels=frame.index, title=title)
        ax.axvline(4.5, color='grey', ls='--', lw=1)
        for (i, j), v in np.ndenumerate(frame.to_numpy()):
            ax.text(j, i, f'{v:.3f}' if np.isfinite(v) else '—', ha='center', va='center',
                    fontsize=9, color='white' if v > ceiling*.55 else '#153245')
    fig.colorbar(im, ax=axes, label='PAWN · median KS', shrink=.85)
    plt.show()
    plt.close(fig)
    print(f"{run.settings['analysed_draws']} draws | {run.settings['groups']} groups | "
          f"{run.settings['C_range_retained_pct']}% of original C range")
    if mean.notna().any().any():
        print(f"Largest cross-model PAWN spread for continuous loss: {(mean.max()-mean.min()).max():.5f}")
    print('Dashes indicate a fixed input or a constant output. Dummy is a sampling check.')
    display(run.table[['sample_mean', 'exceed_pct']].round(2))
    print('Mean paired effects across the four switches for each equation:')
    display(run.switches.groupby('switch', sort=False)[['change_t_ha_yr','changed_pct']].mean().round(3))


def save(destination, run):
    destination.mkdir(parents=True, exist_ok=False)
    run.scores.to_csv(destination/'pawn.csv', index=False)
    run.table.to_csv(destination/'models.csv', index_label='model')
    run.switches.to_csv(destination/'switches.csv', index=False)
    pd.DataFrame([run.settings]).to_csv(destination/'settings.csv', index=False)
    draws = pd.DataFrame(run.x, columns=INPUTS).join(pd.DataFrame(run.y.T, columns=joint.MODELS))
    draws.to_csv(destination/'draws.csv', index_label='draw')


def explore(root, data, scorer):
    sizes = sorted({min(n, len(data.x)) for n in [100, 500, 1000, 2000, 5000, 10000]})
    n = w.Dropdown(description='Draws', options=sizes, value=min(1000, len(data.x)))
    bins = w.Dropdown(description='Groups', options=[5, 10, 20], value=10)
    threshold = w.IntSlider(description='Threshold', min=0, max=300, value=int(data.meta['threshold']))
    shrink = w.IntSlider(description='C range (%)', min=0, max=100, step=10, value=100)
    go = w.Button(description='Compare eight', button_style='success', icon='play')
    out = w.Output()
    state = {}

    @out.capture(clear_output=True, wait=True)
    def refresh(_):
        go.disabled = True
        try:
            print('Running SAFE with matched resamples…', flush=True)
            run = compare(data, scorer, n.value, bins.value, threshold.value, shrink.value)
            show(run)
            state['run'] = run
        finally:
            go.disabled = False
    go.on_click(refresh)
    display(w.VBox([w.HBox([n, bins]), w.HBox([threshold, shrink]), go, out]))
    refresh(None)
    export_button(root/'iMPACT-Test'/'results', data.meta['site']+'_EnsemblePAWN',
                  lambda path: save(path, state['run']))
    return state
