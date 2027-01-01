"""Paired annual routing and SAFE analysis for Explore 9."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import seasonal_sensitivity as lab, mitigation_ensemble as prior

FACTORS = lab.FACTORS + ['TC₀', 'Depth']
LABELS = FACTORS + ['Dummy']


def choices(data, plan):
    enabled = w.Checkbox(value=True, description='Run annual routing')
    strategy = w.Dropdown(options=prior.PACKAGES, value='Both' if plan == 'Untreated' else plan,
                          description='Compare')
    capacity = w.IntSlider(description='TC₀ ± %', min=5, max=75, step=5, value=50)
    depth = w.IntSlider(description='Depth ± %', min=5, max=60, step=5, value=30)
    display(w.VBox([w.HBox([enabled, strategy]), w.HBox([capacity, depth])]))
    return enabled, strategy, capacity, depth


def prepare(root, data):
    folder, passes, archive = None, 2, None
    if data.folder and (data.folder/'processes'/'settings.csv').exists():
        directory = data.folder/'processes'
        meta = pd.read_csv(directory/'settings.csv').iloc[0]
        passes = int(meta['passes'] if 'passes' in meta else meta.before)
        if meta.ensemble != 'Rebuilt Start 10':
            folder = root/'iMPACT-Start'/'results'/meta.ensemble
            if folder.parent != root/'iMPACT-Start'/'results' or not folder.is_dir():
                raise ValueError('Restore the original Start 10 ensemble or choose the example.')
        if data.folder.name.startswith('Montefrio_Mitigation_'):
            archive = pd.read_csv(directory/'totals_t_yr.csv').set_index(['strategy','model'])
    if 'R0' not in data.calendar or not data.calendar.R0.sum() > 0:
        raise ValueError('Explore 8 must include the historical monthly R calendar.')
    net, models, rates, till = prior.prepare(root, data, data.calendar, folder, passes)
    # Compact indices keep the vectorised D8 calculation off the empty raster margins.
    ids = np.full(net.inside.size, -1, dtype=int)
    ids[net.inside.ravel()] = np.arange(net.inside.sum())
    tc = np.where(net.hills, net.area**.7 * net.gradient/.10, np.inf)
    return SimpleNamespace(data=data, net=net, rates=rates, till=till, passes=passes,
                           archive=archive, equations=models.table, ensemble=models.meta['ensemble'],
                           active=ids[net.active.ravel()], outlet=ids[net.outlet],
                           edges=list(zip(ids[net.u], ids[net.v], tc.ravel()[net.u])))


def route(ctx, outside, inside, mask, capacity, depth):
    """Route annual tonnes in batches. Net water equals outgoing minus incoming flux."""
    n = len(outside)
    net = ctx.net
    y = np.empty((3, 16, n))
    for m, rates in enumerate(ctx.rates):
        for start in range(0, n, 512):
            s = slice(start, start+512)
            flux = np.zeros((net.inside.sum(), len(outside[s])))
            source = (rates*net.ha)[:, None] * np.where(mask[:, None], inside[s], outside[s])
            flux[ctx.active] = source
            y[0, 2*m:2*m+2, s] = source.sum(axis=0)
            incoming = np.zeros_like(flux)
            cap = capacity[s]
            for i, j, factor in ctx.edges:
                sent = np.minimum(incoming[i]+flux[i], factor*cap)
                incoming[j] += sent
                flux[i] = sent-incoming[i]
            delivered = incoming[ctx.outlet]
            np.testing.assert_allclose(flux.sum(axis=0), delivered, atol=1e-8)
            y[2, 2*m:2*m+2, s] = .75*delivered
            water = flux[ctx.active]
            for t, law in enumerate(prior.LAWS):
                local = water + (net.ha*ctx.till[law])[:, None]*(depth[s]/.15)
                y[1, 2*m+t, s] = np.maximum(local, 0).sum(axis=0)
    return y


def simulate(ctx, plan, x, untreated=None):
    m = ctx.data.months
    rain = m.R_trial.to_numpy()*x[:, lab.SEASON]
    original = m.C.to_numpy()
    protected = original + x[:, 5:6]*(m.C_cover.to_numpy()-original) if plan != 'Strips' else original
    scale = x[:, 4]/(m.R_trial @ m.C)
    outside = (rain*original).sum(axis=1)*scale
    inside = (rain*protected).sum(axis=1)*scale
    if plan != 'Cover':
        inside *= 1-x[:, 6]*(1-ctx.data.strip_ratio)
    mask = ctx.data.masks[plan][ctx.net.active]
    if untreated is None:
        untreated = route(ctx, outside, outside, mask, x[:, 7], x[:, 8])
    treated = route(ctx, outside, inside, mask, x[:, 7], x[:, 8])
    return untreated, treated


def process_inputs(X, seed, capacity, depth):
    # Independent stream, paired across every plan and formulation.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9]))
    extra = [20., .15] * (1 + rng.uniform(-1, 1, (len(X), 2))*np.array([capacity, depth])/100)
    return np.column_stack([X, extra])


def analyse(ctx, plan, X, seed, capacity, depth, bins=8):
    x = process_inputs(X, seed, capacity, depth)
    ref, treated = simulate(ctx, plan, np.vstack([np.r_[np.ones(7), 20., .15], x]))
    nominal = {}
    for name, array in [('Untreated', ref), (plan, treated)]:
        frame = pd.DataFrame(array[:, :, 0].T, index=prior.NAMES, columns=prior.METRICS)
        nominal[name] = frame
        if ctx.archive is not None:
            expected = ctx.archive.loc[name].loc[prior.NAMES, prior.METRICS]
            np.testing.assert_allclose(frame, expected, rtol=1e-5, atol=1e-8)
    print('Nominal budgets match Explore 8.' if ctx.archive is not None else 'Rebuilt nominal budgets.')
    outputs = {'Remaining': treated[:, :, 1:], 'Avoided': (ref-treated)[:, :, 1:]}
    cache, frames = {}, {}
    for question, array in outputs.items():
        for metric, models in zip(prior.METRICS, array):
            for name, y in zip(prior.NAMES, models):
                key = y.tobytes()
                if key not in cache:
                    cache[key] = lab.scores(x, y.copy(), seed, factors=FACTORS, bins=bins)
                frames[question, metric, name] = cache[key]
    scores = pd.concat(frames, names=['question','metric','model','factor'])
    settings = dict(plan=plan, passes=ctx.passes, ensemble=ctx.ensemble, TC0_pct=capacity,
                    depth_pct=depth, storage_pct=25, common_ha=ctx.net.active.sum()*ctx.net.ha,
                    treated_ha=ctx.data.masks[plan][ctx.net.active].sum()*ctx.net.ha)
    return SimpleNamespace(scores=scores, inputs=pd.DataFrame(x, columns=FACTORS), outputs=outputs,
                           nominal=pd.concat(nominal, names=['plan','model']), settings=settings,
                           equations=ctx.equations)


def studio(run):
    def draw(question, metric):
        scores = run.scores.xs((question, metric), level=('question', 'metric'))
        frame = scores.PAWN.unstack().loc[prior.NAMES, LABELS]
        fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
        top = max(.5, frame.max().max())
        im = ax.imshow(frame, cmap='YlGnBu', vmin=0, vmax=top, aspect='auto')
        ax.set(yticks=range(16), yticklabels=frame.index, xticks=range(len(LABELS)),
               xticklabels=LABELS, title=f"{run.settings['plan']} · {question} · {metric} (t/yr)")
        ax.tick_params(axis='x', rotation=35)
        for (i,j), v in np.ndenumerate(frame.values):
            ax.text(j,i,'–' if np.isnan(v) else f'{v:.2f}', ha='center', va='center',
                    color='white' if v > top*.52 else '#122e40', fontsize=9)
        fig.colorbar(im, ax=ax, label='PAWN')
        plt.show()
        plt.close(fig)
        real = frame[FACTORS].dropna(how='all')
        if real.empty:
            print('Constant output. No sensitivity ranking.')
        else:
            leaders = real.eq(real.max(axis=1), axis=0)
            print('First including ties', leaders.sum()[leaders.any()].to_dict())
            print('Leading score at or below dummy', int((real.max(axis=1)<=frame.Dummy).sum()))
    q = w.ToggleButtons(options=['Remaining','Avoided'], value='Avoided')
    metric = w.ToggleButtons(options=prior.METRICS, value='Positive net')
    display(q, metric, w.interactive_output(draw, dict(question=q, metric=metric)))
    return q, metric


def save(path, run):
    folder = path/'processes'
    folder.mkdir()
    run.inputs.to_csv(folder/'inputs.csv', index_label='draw')
    run.scores.to_csv(folder/'indices.csv')
    run.nominal.to_csv(folder/'nominal_t_yr.csv')
    run.equations.to_csv(folder/'formulations.csv', index_label='model')
    pd.DataFrame([run.settings]).to_csv(folder/'settings.csv', index=False)
    pd.concat({(q,k): pd.DataFrame(a.T, columns=prior.NAMES)
               for q, values in run.outputs.items() for k,a in zip(prior.METRICS, values)},
              names=['question','metric','draw']).to_csv(folder/'outputs_t_yr.csv')
