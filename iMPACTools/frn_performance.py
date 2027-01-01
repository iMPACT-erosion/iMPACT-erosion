"""Matched western FRN comparisons for Test 6."""
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import erosion_history, observed_budget, observed_erosion, redistribution_history

KEY = ['ID', 'row', 'col']
STATIC = ['Gross', 'Water', 'Tillage', 'Combined']
HIST = ['water_mean', 'tillage_mean', 'combined_mean']
LABELS = dict(zip(STATIC + HIST, ['4 · Gross', '4 · Water', '4 · Tillage', '4 · Combined',
                                  '5 · Water', '5 · Tillage', '5 · Combined']))


def inputs(root, site):
    base = root / 'iMPACT-Test' / 'results'
    def dropdown(name):
        return w.Dropdown(description=name, layout=w.Layout(width='90%'))
    tracer, snapshot, history = [dropdown(x) for x in ('FRN', 'Test 4', 'Test 5')]
    tracer.options = [t for t in ('Pu', 'Cs')
                      if (root/'Case_studies'/site/'soil_loss'/f'SL_{t}.xlsx').exists()]
    tracer.index = 0

    def choices(kind, required, fallback, source=None):
        items = []
        for path in sorted(base.glob(site+'_'+kind+'_*'), reverse=True):
            if not all((path/f).is_file() for f in required):
                continue
            if source:
                meta = pd.read_csv(path/'settings.csv').iloc[0]
                if meta['source'] != source or meta['site'] != site:
                    continue
            items.append((path.name, path))
        return items + [(fallback, None)]

    def update(change=None):
        snapshot.options = choices('Observed', ['settings.csv', 'model_points.csv'],
                                   'Rebuild · Start 11 defaults, all eligible sites', tracer.value)
        snapshot.index = 0
    tracer.observe(update, names='value')
    update()
    history.options = choices('History', ['summary.csv', 'annual_loss.csv', 'redistribution/FRN_means.csv'],
                              'Rebuild · Test 5 defaults, 90% coverage')
    history.index = 0
    display(w.VBox([tracer, snapshot, history]))
    return tracer, snapshot, history


def default_history(root, site, maps, points):
    """Mirror Test 5 default cover and passes using its own rainfall and routing tools."""
    _, annual, rain = erosion_history.rainfall(root/'Case_studies'/site)
    start = (annual.index.min() + annual.index.max()) // 2
    table = annual.loc[annual.complete & (annual.coverage >= .9)].copy()
    depths = rain.loc[table.index]
    mfi = depths.pow(2).sum(axis=1).div(depths.sum(axis=1).replace(0, np.nan)).fillna(0.)
    table['R_proxy'] = 700 * mfi / mfi.mean()
    table['C'] = np.where(table.index < start, .20, .10)
    pattern = maps.K * maps.LS
    table['scenario'] = np.nanmean(pattern) * table.R_proxy * table.C
    result = dict(table=table, settings=dict(site=site))
    series = redistribution_history.route_years(root, site, result, pattern)
    rc = (points.row.to_numpy(), points.col.to_numpy())
    frame = points[KEY+['Z']].copy()
    frame['water_mean'] = series.water.mean(axis=0)[rc]
    frame['tillage_mean'] = series.per_pass[rc] * np.where(table.index < start, 2, 0).mean()
    frame['combined_mean'] = frame.water_mean + frame.tillage_mean
    return frame, table.index.tolist()


def western_samples(orchard, maps, tracer):
    raw = orchard.tables[tracer]
    points = raw.loc[maps.valid[raw.row.to_numpy(), raw.col.to_numpy()]].copy()
    # Protect the columns reserved by the calibration exercise before any run-specific filter.
    boundary = points.loc[points.Z >= 0, 'col'].quantile(.70)
    if tracer == 'Pu':
        boundary = min(boundary, points.col.quantile(.70))
    return points.loc[points.col <= boundary].copy()


def match(root, site, maps, tracer, snapshot, history):
    orchard = observed_erosion.load_site(root/'Case_studies'/site)
    west = western_samples(orchard, maps, tracer)
    if snapshot is None:
        static, _ = observed_budget.sample_run(root, orchard, west, None)
    else:
        static = pd.read_csv(snapshot/'model_points.csv')
    if history is None:
        past, years = default_history(root, site, maps, west)
    else:
        meta = pd.read_csv(history/'summary.csv').iloc[0]
        years = pd.read_csv(history/'annual_loss.csv').year.tolist()
        if meta.site != site or len(years) != meta.used_years or len(set(years)) != len(years):
            raise ValueError('Check the orchard and retained years in the Test 5 export.')
        past = pd.read_csv(history/'redistribution'/'FRN_means.csv')
        past = past.loc[past.source == tracer]
    paired = common_samples(west, static, past)
    print(f'{site} · {tracer} | {len(paired)} common western samples of {len(west)} eligible')
    print('Test 5 retained years:', ', '.join(map(str, years)))
    if len(paired) < 2:
        print('Too few pairs. Try the Test 4 reference or a less restrictive D8 filter.')
    return paired, years


def common_samples(west, static, past):
    """Use identical checks for in-memory lesson results and notebook exports."""
    paired = west[KEY+['X','Y','Z']].copy()
    for frame, fields in [(static, STATIC), (past, HIST)]:
        paired = paired.merge(frame[KEY+['Z']+fields], on=KEY, how='inner',
                              suffixes=('', '_saved'), validate='one_to_one')
        if not np.allclose(paired.Z, paired.pop('Z_saved'), atol=1e-8, rtol=1e-8):
            raise ValueError('Recorded Z changed. Recreate the upstream exports.')
    paired = paired.loc[np.isfinite(paired[list(LABELS)]).all(axis=1)].reset_index(drop=True)
    for water, tillage, combined in [STATIC[1:], HIST]:
        if not np.allclose(paired[water]+paired[tillage], paired[combined], atol=1e-5):
            raise ValueError('Check water and tillage rates in the selected export.')
    return paired


def compare(pairs, scores, maps):
    if len(pairs) < 2:
        return {}
    sign = w.Dropdown(description='Z sign', options=[('Unverified',0),('Positive loss',1),('Positive gain',-1)])
    model = w.Dropdown(description='Model', options=[(v,k) for k,v in LABELS.items()], value='combined_mean')
    point = w.Dropdown(description='ID', options=[(str(v),i) for i,v in enumerate(pairs.ID)])
    threshold = w.FloatSlider(description='t/ha/yr', min=0, max=max(10,np.ceil(pairs.Z.abs().max())),
                              value=10, step=.5, continuous_update=False)
    state = dict(controls=(sign, model, point, threshold))

    def draw(s, key, i, limit):
        frame = pairs.copy()
        models = frame[list(LABELS)]
        table = pd.DataFrame(index=list(LABELS))
        table['rho_raw_Z'] = models.rank().corrwith(frame.Z.rank())
        y = frame.Z
        if s:
            y = frame['assumed_FRN'] = s * frame.Z
            results = pd.DataFrame({k:scores(y,p) for k,p in models.items()}).T
            table = table.join(results)
            table['Missed'] = ((models <= limit).mul(y > limit,axis=0)).sum()
            table['Extra'] = ((models > limit).mul(y <= limit,axis=0)).sum()
            frame['error'] = frame[key] - y
            frame['missed'] = (frame[key] <= limit) & (y > limit)
            frame['extra'] = (frame[key] > limit) & (y <= limit)
            delta = frame['delta_abs_error'] = abs(frame.combined_mean-y) - abs(frame.Combined-y)
            print(f'ΔMAE (5 combined − 4 combined) {delta.mean():+.2f} | '
                  f'Without ID {frame.ID.iloc[i]} {delta.drop(i).mean():+.2f} t/ha/yr')
        table.index = table.index.map(LABELS)
        state.update(points=frame, metrics=table, settings=dict(hypothesis=sign.label,
                     model=LABELS[key], focus_ID=frame.ID.iloc[i], threshold=limit))
        display(table.round(3))
        fig, (spatial, ax, bar) = plt.subplots(1,3,figsize=(12,4),layout='constrained')
        spatial.imshow(np.where(maps.valid, 1., np.nan), cmap='Greys', vmin=0, vmax=6)
        values = frame.error if s else frame[key]
        bound = max(1e-8, values.abs().max())
        dots = spatial.scatter(frame.col, frame.row, c=values, cmap='RdBu_r', vmin=-bound,
                               vmax=bound, edgecolors='black', linewidths=.5, s=40)
        spatial.scatter(frame.col.iloc[i], frame.row.iloc[i], s=150, facecolors='none',
                        edgecolors='purple', linewidths=2)
        spatial.set_title('Prediction − FRN' if s else 'Prediction')
        spatial.set_axis_off()
        fig.colorbar(dots, ax=spatial, orientation='horizontal', shrink=.85, label='t/ha/yr')
        ax.scatter(y, frame[key], color='#197876')
        ax.scatter(y.iloc[i], frame[key].iloc[i], s=150, facecolors='none', edgecolors='purple', lw=2)
        ax.set(xlabel='Assumed FRN (t/ha/yr)' if s else 'Recorded Z', ylabel='Model (t/ha/yr)',
               title=LABELS[key])
        if s:
            ends = [min(y.min(),frame[key].min()),max(y.max(),frame[key].max())]
            ax.plot(ends,ends,'--',color='grey')
            ax.axvline(limit,color='grey',lw=.6)
            ax.axhline(limit,color='grey',lw=.6)
            bar.axvline(y.iloc[i],color='purple',ls='--',label='Assumed FRN')
            bar.legend(fontsize=8)
        bar.barh(list(LABELS.values()),models.iloc[i],color=['#217f82']*4+['#ce7931']*3)
        bar.axvline(0,color='black',lw=.6)
        bar.set(xlabel='Signed rate (t/ha/yr)',title=f'ID {frame.ID.iloc[i]} · Z = {frame.Z.iloc[i]:.2f}')
        plt.show()
        plt.close(fig)
        if s:
            display(frame[['ID','assumed_FRN',key,'error','missed','extra','delta_abs_error']].round(2))

    out = w.interactive_output(draw,dict(s=sign,key=model,i=point,limit=threshold))
    display(w.VBox([w.HBox([sign,model]), w.HBox([point,threshold]),out]))
    return state
