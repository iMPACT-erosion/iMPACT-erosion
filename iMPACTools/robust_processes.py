"""Paired, model-wise robustness diagnostics for Explore 10."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import robust_decisions as core, seasonal_processes as spatial
from .mitigation_ensemble import NAMES, METRICS


def source_maps(data):
    if data.origin == 'Explore 8 default':
        return None
    if not data.origin.startswith(('Montefrio_Mitigation_', 'Montefrio_Combined_')) or any(
            sep in data.origin for sep in ('/', '\\')):
        raise ValueError('Check the original spatial source in Explore 9 settings.')
    return data.folder.parent/data.origin


def option(data):
    folder = source_maps(data)
    missing = folder is not None and not folder.is_dir()
    if missing:
        print('Restore the original maps in', data.origin, 'to run the spatial comparison.')
    enabled = w.Checkbox(value=not missing, disabled=missing, description='Compare 16 formulations')
    display(enabled)
    return enabled


def prepare(root, data):
    base = data.spatial
    if base is None:
        base = core.lab.load(root, source_maps(data))
        np.testing.assert_allclose(base.summary, data.plans[base.summary.columns], rtol=1e-5)
        monthly = pd.read_csv(data.folder/'monthly.csv', index_col='month')
        np.testing.assert_allclose(base.months, monthly.loc[base.months.index, base.months.columns])
    archive = data.folder/'processes' if data.spatial is None else None
    archived = archive is not None and archive.is_dir()
    if archived:
        meta = pd.read_csv(archive/'settings.csv').iloc[0]
        inputs = pd.read_csv(archive/'inputs.csv', index_col='draw').loc[data.inputs.index, spatial.FACTORS]
        np.testing.assert_allclose(inputs[core.lab.FACTORS], data.inputs)
        prior = pd.read_csv(archive/'outputs_t_yr.csv', index_col=['question','metric','draw'])
        print('Replaying Explore 9 inputs and checking', meta.plan, 'against its saved outputs.')
    else:
        x = spatial.process_inputs(data.inputs.to_numpy(), data.seed, 50, 30)
        inputs = pd.DataFrame(x, index=data.inputs.index, columns=spatial.FACTORS)
        print('Added Explore 9 default ranges for TC₀ (10–30) and depth (0.105–0.195 m).')
    if not np.isfinite(inputs.values).all() or (inputs[['TC₀','Depth']] <= 0).any().any():
        raise ValueError('Check the Explore 9 process inputs.')
    ctx = spatial.prepare(root, base)
    x = np.vstack([np.r_[np.ones(7), 20., .15], inputs.to_numpy()])
    arrays = {}
    for plan in core.PLANS[1:]:
        ref, arrays[plan] = spatial.simulate(ctx, plan, x, arrays.get('Untreated'))
        arrays['Untreated'] = ref
    if ctx.archive is not None:
        for plan, a in arrays.items():
            np.testing.assert_allclose(a[:, :, 0].T, ctx.archive.loc[plan].loc[NAMES, METRICS],
                                       rtol=1e-5, atol=1e-8)
        print('All four nominal plans match Explore 8.')
    if archived:
        for q, a in [('Remaining', arrays[meta.plan]), ('Avoided', ref-arrays[meta.plan])]:
            for metric, values in zip(METRICS, a):
                saved = prior.xs((q, metric), level=('question','metric')).loc[inputs.index, NAMES]
                np.testing.assert_allclose(values[:, 1:].T, saved, rtol=1e-5, atol=1e-7)
        print('All paired remaining and avoided tonnes match Explore 9.')
    cube = np.stack([arrays[k][:, :, 1:] for k in core.PLANS], axis=-1)
    info = dict(ensemble=ctx.ensemble, passes=ctx.passes, common_ha=ctx.net.active.sum()*ctx.net.ha,
                checked_plan=meta.plan if archived else 'No saved process outputs', seed=data.seed)
    return SimpleNamespace(cube=cube, inputs=inputs, info=info, equations=ctx.equations, data=data)


def assess(run, metric, cost, budget, target, draws, rule):
    plans = [p for p in core.PLANS if cost[p] <= budget+1e-8]
    ids = run.inputs.index.get_indexer(draws)
    if (ids < 0).any() or not len(ids):
        raise ValueError('Check paired draw identifiers.')
    values = run.cube[METRICS.index(metric)][:, ids, :][:, :, [core.PLANS.index(p) for p in plans]]
    best = values.min(axis=2, keepdims=True)
    regret = values-best
    gap = values-values[:, :, :1]*(1-target/100)
    measures = {'Mean loss': values.mean(axis=1), 'Worst loss': values.max(axis=1),
                'Max regret': regret.max(axis=1), 'Target met (%)': 100*(gap <= 1e-8).mean(axis=1),
                'Max shortfall': np.maximum(gap, 0).max(axis=1)}
    by_model = pd.DataFrame({k: a.ravel() for k,a in measures.items()},
                            index=pd.MultiIndex.from_product([NAMES, plans], names=['model','plan']))
    report = pd.DataFrame({k: (a.min(axis=0) if k=='Target met (%)' else a.max(axis=0))
                           for k,a in measures.items()}, index=plans)
    report.insert(0, '€/yr', cost.loc[plans])
    winners = [core.leaders(by_model.loc[m], rule) for m in NAMES]
    report['First incl. ties'] = [sum(p in row for row in winners) for p in plans]
    leaders = core.leaders(report, rule)
    # A concrete counterexample for each feasible choice.
    rows = []
    for j, p in enumerate(plans):
        m, i = np.unravel_index(regret[:, :, j].argmax(), regret.shape[:2])
        rows.append(dict(plan=p, model=NAMES[m], draw=draws[i], loss=values[m,i,j],
                         best=plans[values[m,i].argmin()], regret=regret[m,i,j]))
    return SimpleNamespace(run=run, metric=metric, rule=rule, target=target, budget=budget,
                           report=report, by_model=by_model, leaders=leaders, draws=draws,
                           cases=pd.DataFrame(rows).set_index('plan'), values=values, regret=regret)


def studio(run, cost, settings, draws):
    metric = w.ToggleButtons(options=METRICS, value='Positive net')
    rule = w.Dropdown(options=core.RULES, description='Rule', value=settings['rule'])
    target = w.IntSlider(description='Save (%)', min=0, max=60, step=5, value=settings['target'],
                         continuous_update=False)
    def draw(metric, rule, target):
        result = assess(run, metric, cost, settings['budget'], target, draws, rule)
        a = result.by_model[rule].unstack().loc[NAMES, result.report.index]
        fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
        high = rule == 'Target met (%)'
        im = ax.imshow(a, cmap='YlGnBu' if high else 'YlGnBu_r', aspect='auto')
        ax.set(yticks=range(16), yticklabels=NAMES, xticks=range(len(a.columns)), xticklabels=a.columns,
               title=f'{metric} · {rule} · darker is better')
        for (i,j), v in np.ndenumerate(a.values):
            win = a.columns[j] in core.leaders(result.by_model.loc[NAMES[i]], rule)
            colour = 'white' if (im.norm(v)>.53 if high else im.norm(v)<.47) else '#122e40'
            ax.text(j,i, f'{v:.2f}'+(' *' if win else ''), ha='center', va='center', color=colour)
        fig.colorbar(im, ax=ax, label='%' if high else 't/yr')
        plt.show()
        plt.close(fig)
        print('Robust choice ·', ' / '.join(result.leaders), '·', len(draws), 'draws per model')
        display(result.report.round(2))
    opts = dict(metric=metric, rule=rule, target=target)
    display(metric, w.HBox([rule,target]), w.interactive_output(draw, opts))
    return opts


def save(path, result):
    folder = path/'processes'
    folder.mkdir()
    pd.DataFrame([dict(result.run.info, metric=result.metric, rule=result.rule, target=result.target,
                       budget=result.budget, leaders=' / '.join(result.leaders),
                       draws_per_model=len(result.draws))]).to_csv(folder/'decision.csv', index=False)
    result.run.equations.to_csv(folder/'formulations.csv', index_label='model')
    result.report.to_csv(folder/'robust.csv', index_label='plan')
    result.by_model.to_csv(folder/'per_model.csv')
    result.cases.to_csv(folder/'max_regret_cases.csv')
    result.run.inputs.loc[result.draws].to_csv(folder/'inputs.csv', index_label='draw')
    index = pd.MultiIndex.from_product([NAMES, result.draws], names=['model','draw'])
    for name, a in [('loss', result.values), ('regret', result.regret)]:
        pd.DataFrame(a.reshape(len(index), -1), index=index, columns=result.report.index).to_csv(
            folder/(name+'_t_yr.csv'))
