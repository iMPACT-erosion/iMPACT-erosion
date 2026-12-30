"""Spatial holdout and predictive mixtures for the eight Test 9 calibrations."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import equifinality as eq
from . import joint_monte_carlo as joint

MODELS = joint.MODELS
GROUPS = ['West best', 'Accepted', 'All eight']


def choose(root, site, source):
    options = []
    for path in sorted((root/'iMPACT-Test'/'results').glob(site+'_EnsembleCalibration_*'), reverse=True):
        if all((path/f).exists() for f in ('models.csv', 'points.csv', 'settings.csv')):
            meta = pd.read_csv(path/'settings.csv').iloc[0]
            if meta.site == site and meta.targets == source:
                options.append((path.name, path))
    menu = w.Dropdown(options=options+[('Rebuild Test 9 teaching ensemble', None)],
                      description='Eight fits', layout=w.Layout(width='95%'))
    display(menu)
    return menu


def _saved(path, site, source, points):
    meta = pd.read_csv(path/'settings.csv').iloc[0].to_dict()
    table = pd.read_csv(path/'models.csv', index_col='model').loc[MODELS]
    saved = pd.read_csv(path/'points.csv', dtype={'ID':str})
    if (meta['site'] != site or meta['targets'] != source or len(table) != 8
            or not pd.api.types.is_bool_dtype(saved.fit) or saved.loc[~saved.fit, 'target'].notna().any()):
        raise ValueError('Check the orchard, target source and blind split from Test 9.')
    keys = ['ID', 'row', 'col']
    ref = points.assign(ID=points.ID.astype(str))[keys+['X','Y','fit','target']]
    aligned = saved.merge(ref, on=keys, suffixes=('', '_ref'), how='left', validate='one_to_one')
    west = aligned.fit.to_numpy()
    if (not (aligned.fit == aligned.fit_ref).all()
            or not np.allclose(aligned[['X','Y']], aligned[['X_ref','Y_ref']])
            or not np.allclose(aligned.target[west], aligned.target_ref[west])
            or west.sum() != meta['west'] or (~west).sum() != meta['east']):
        raise ValueError('Targets, locations or split changed. Select the matching Test 9 data.')
    c = table.C_fit.to_numpy()
    if not ((c > 0) & (c <= 1)).all():
        raise ValueError('Recovering potential from a saved map requires positive C. Rebuild the teaching example.')
    x = aligned[MODELS].to_numpy().T/c[:, None]
    return meta, table, x, aligned[ref.columns].assign(target=aligned.target_ref)


def fit(x, y):
    """One bounded least-squares coefficient per row."""
    return np.clip((x*y).sum(axis=-1)/(x*x).sum(axis=-1), 0, 1)


def load(root, site, maps, points, source, path):
    if path is None:
        ensemble = joint.load(root, site, maps)
        data = eq.prepare(ensemble, points, source)
        x = data.selected
        sample = points.loc[data.points.index, ['ID','row','col','X','Y','fit','target']].copy()
        coeff = fit(x[:, data.west], sample.loc[sample.fit,'target'].to_numpy())
        table = eq.summary(data, dict(zip(MODELS, coeff)), .20)
        meta = dict(data.settings, allowance_pct=5, calibration='Rebuilt Test 9')
    else:
        meta, table, x, sample = _saved(path, site, source, points)
        meta['calibration'] = path.name
    west = sample.fit.to_numpy()
    y = sample.target.to_numpy()
    if (min(west.sum(), (~west).sum()) < 2 or not (np.isfinite(x) & (x > 0)).all()
            or not np.isfinite(y).all()):
        raise ValueError('Need two points per side, positive potential and finite targets.')
    c = table.C_fit.to_numpy()
    errors = x[:, west]*c[:, None] - y[west]
    if (not np.allclose(c, fit(x[:,west], y[west]))
            or not np.allclose(np.sqrt((errors**2).mean(axis=1)), table.RMSE_fit)):
        raise ValueError('The western data do not reproduce the frozen Test 9 calibration.')
    print(f"{site} · {source} | {meta['scenario']} | {meta['calibration']}")
    print(f"West: {west.sum()} | East: {(~west).sum()} | Test 9 allowance: {meta['allowance_pct']:g}%")
    return SimpleNamespace(meta=meta, table=table, x=x, west=west, sample=sample.reset_index(drop=True))


def freeze(data, allowance, seed=42, repeats=3000):
    """Use only western observations. Pair the resampling indices across models."""
    west = data.west
    x, new = data.x[:, west], data.x[:, ~west]
    y = data.sample.target.to_numpy()[west]
    c = data.table.C_fit.to_numpy()
    if not np.isfinite(allowance) or allowance < 0:
        raise ValueError('Use a non-negative RMSE allowance.')
    _, accepted = eq.accepted(data.table, allowance)
    _, tied = eq.accepted(data.table, 0)
    members = {m:[j] for j, m in enumerate(MODELS)}
    members.update(zip(GROUPS, [[np.flatnonzero(tied)[0]], np.flatnonzero(accepted).tolist(), list(range(8))]))
    idx = np.random.default_rng(seed).integers(len(y), size=(repeats,len(y)))
    residual_idx = np.random.default_rng(seed+1).integers(len(y), size=(repeats,new.shape[1]))
    draws = []
    for i, potential in enumerate(x):
        boot = fit(potential[idx], y[idx])
        e = y/potential - c[i]
        noise = (e-e.mean())[residual_idx]
        draws.append(np.maximum(0, boot[:,None]+noise)*new[i])
    return SimpleNamespace(data=data, members=members, fitted=c[:,None]*new,
                           draws=np.stack(draws), allowance=allowance, seed=seed, repeats=repeats)


def intervals(run, group, level):
    idx = run.members[group]
    values = run.fitted[idx]
    pooled = run.draws[idx].reshape(-1, values.shape[1])
    tail = (100-level)/2
    low, high = np.percentile(pooled, [tail, 100-tail], axis=0)
    return pd.DataFrame(dict(prediction=values.mean(axis=0), model_min=values.min(axis=0),
                             model_max=values.max(axis=0), low=low, high=high, width=high-low))


def evaluate(run, level):
    east = run.data.sample.loc[~run.data.west].reset_index(drop=True)
    y = east.target.to_numpy()
    details, rows = [], []
    for group, ids in run.members.items():
        t = intervals(run, group, level)
        err = t.prediction.to_numpy()-y
        covered = (t.low <= y) & (y <= t.high)
        penalty = (t.low-y).clip(lower=0) + (y-t.high).clip(lower=0)
        score = t.width + 2*penalty/(1-level/100)
        details.append(east.join(t).assign(model=group, error=err, covered=covered, interval_score=score))
        rows.append(dict(model=group, members=', '.join(MODELS[i] for i in ids),
                         RMSE=np.sqrt(np.mean(err**2)), MAE=np.mean(abs(err)), bias=err.mean(),
                         hits=int(covered.sum()), n=len(east), coverage_pct=100*covered.mean(),
                         mean_width=t.width.mean(), interval_score=score.mean()))
    return pd.DataFrame(rows).set_index('model'), pd.concat(details, ignore_index=True)


def explore(run):
    group = w.Dropdown(description='Forecast', options=GROUPS+MODELS, value='Accepted')
    level = w.SelectionSlider(description='Level (%)', options=[50,70,80,90,95,99],value=90)
    reveal = w.Checkbox(description='Reveal eastern targets', value=False)
    east = run.data.sample.loc[~run.data.west].reset_index(drop=True)
    def draw(key, percent, visible):
        t = intervals(run,key,percent)
        fig, ax = plt.subplots(figsize=(9,max(3.5,.4*len(t))),layout='constrained')
        ax.hlines(t.index,t.low,t.high,lw=9,color='#b5e0dc',label='Predictive interval')
        ax.hlines(t.index,t.model_min,t.model_max,lw=3,color='#176565',label='Fitted model range')
        ax.scatter(t.prediction,t.index,color='#122d50',label='Point prediction',zorder=3)
        if visible:
            ax.scatter(east.target,t.index,color='#c4481d',marker='x',s=55,zorder=4,label='Target')
        ax.set(yticks=t.index,yticklabels=east.ID,xlabel='Loss (t/ha/yr)',
               title=f'{key} · {percent}% interval · eastern points')
        ax.invert_yaxis()
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,fontsize=9)
        plt.show()
        plt.close(fig)
        print('Members:', ', '.join(MODELS[i] for i in run.members[key]))
        if visible:
            metrics,_ = evaluate(run,percent)
            display(metrics.loc[[key]].round(3))
    panel = w.interactive_output(draw,dict(key=group,percent=level,visible=reveal))
    display(w.VBox([w.HBox([group,level]),reveal,panel]))
    return level


def spatial_folds(data, allowance):
    """Refit C and reselect members inside each training partition."""
    sample = data.sample
    zones = np.searchsorted(np.quantile(sample.col,[1/3,2/3]),sample.col)
    y = sample.target.to_numpy()
    frames = []
    for j, zone in enumerate(['West','Middle','East']):
        held = zones == j
        if not held.any() or (~held).sum() < 2:
            raise ValueError('Three populated spatial bands are required.')
        x = data.x[:, ~held]
        c = fit(x,y[~held])
        train = pd.DataFrame({'RMSE_fit':np.sqrt(((x*c[:,None]-y[~held])**2).mean(axis=1))})
        keep = eq.accepted(train,allowance)[1].to_numpy()
        best = np.flatnonzero(eq.accepted(train,0)[1])[0]
        pred = data.x[:,held]*c[:,None]
        frame = sample.loc[held,['ID','row','col','target']].copy()
        frame[MODELS] = pred.T
        frame['West best'] = pred[best]
        frame['Accepted'] = pred[keep].mean(axis=0)
        frame['All eight'] = pred.mean(axis=0)
        frame['zone'] = zone
        frame['training_best'] = MODELS[best]
        frame['training_set'] = ', '.join(np.array(MODELS)[keep])
        frames.append(frame)
    out = pd.concat(frames).sort_index().rename(columns={'West best':'Training best'})
    return out


def save(destination, run, level, folds):
    metrics, detail = evaluate(run,level)
    destination.mkdir(parents=True,exist_ok=False)
    settings = dict(run.data.meta, allowance_pct=run.allowance, level_pct=level,
                    bootstrap_seed=run.seed, resamples_per_model=run.repeats)
    pd.DataFrame([settings]).to_csv(destination/'settings.csv',index=False)
    metrics.to_csv(destination/'metrics.csv')
    detail.to_csv(destination/'intervals.csv',index=False)
    run.data.table.to_csv(destination/'calibrations.csv',index_label='model')
    folds.to_csv(destination/'spatial_folds.csv',index=False)
