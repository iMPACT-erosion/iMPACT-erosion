"""Storm experiments for Explore 3. Depths are mm per ten minutes."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display
from .erosivity import read_record, catalogue, storm, SOURCES
from .scenario_baseline import load_reference

SITE, FILE, STEP = next(v for v in SOURCES.values() if v[0] == 'Montefrio')


def inputs(root):
    rain = read_record(root/'Case_studies'/SITE/'climate'/FILE, STEP)
    events = catalogue(rain, STEP)
    excluded = events.loc[~events.bounded, 'start'].dt.year
    complete = rain.notna().groupby(rain.index.year).all()
    years = complete.index[complete & ~complete.index.isin(excluded)]
    if not len(years):
        raise ValueError('No complete years for this experiment.')
    rain = rain[rain.index.year.isin(years)]
    events = events[events.start.dt.year.isin(years)].copy().reset_index(drop=True)
    if not events['last'].dt.year.eq(events.start.dt.year).all():
        raise ValueError('Review events crossing year boundaries before using this record.')
    events['month'] = events.start.dt.to_period('M')
    same = events.month == events['last'].dt.to_period('M')
    events['scale'] = 0.
    for _, group in events[same].groupby('month'):
        target = group.mm.idxmax()
        events.loc[group.index, 'scale'] = -1.
        events.loc[target, 'scale'] = group.mm.drop(target).sum()/group.mm[target]
    depths = [rain.loc[r.start:r.last].to_numpy() for r in events.itertuples()]
    return rain, events, depths


def evaluate(events, depths, transform, within, between):
    if not (0 <= within < 100 and 0 <= between < 100):
        raise ValueError('Keep some rain in every original wet interval.')
    series = [transform(p, r.peak_start, within, between, r.scale)
              if r.start.month == r.last.month else p.copy()
              for p, r in zip(depths, events.itertuples())]
    scores = pd.DataFrame([storm(p, STEP) for p in series])
    table = events[['start','last','month','mm','I30','energy','eligible','EI30']].copy()
    for field in ['mm','I30','energy','eligible','EI30']:
        table[field+'_new'] = scores[field]
    table['delta'] = table.EI30_new - table.EI30
    return table, series


def paired_series(rain, table, series):
    paired = rain.to_frame('reference_mm')
    paired['scenario_mm'] = rain
    for r, v in zip(table.itertuples(), series):
        paired.loc[r.start:r.last, 'scenario_mm'] = v
    return paired


def overview(p, q, title):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), width_ratios=[2,2,1.1],
                             layout='constrained')
    colors = ['#176b86','#bf542e']
    labels = ['Reference','Scenario']
    scores = [storm(v, STEP) for v in (p,q)]
    for ax, v, info, color, label in zip(axes, (p,q), scores, colors, labels):
        left = info['peak_start']*STEP
        ax.axvspan(left, left+30, color='#f7c265', alpha=.38)
        ax.bar(np.arange(len(v))*STEP, v*6, width=9, align='edge', color=color)
        ax.set(title=f"{label}  ·  {v.sum():.1f} mm  ·  I₃₀ {info['I30']:.1f}",
               xlabel='Minutes from start', ylim=(0, max(p.max(),q.max())*6.6))
    axes[0].set_ylabel('Intensity (mm/h)')
    values = [s['EI30'] for s in scores]
    bars = axes[2].bar(labels, values, color=colors, width=.62)
    axes[2].bar_label(bars, fmt='%.1f', padding=3)
    axes[2].set(title='Retained EI₃₀', ylim=(0,max(1,max(values)*1.24)), yticks=[])
    for ax in axes:
        ax.spines[['right','top']].set_visible(False)
    fig.suptitle(title, fontweight='bold', color='#173d50')
    return fig


def studio(events, depths, transform):
    examples = pd.to_datetime(['2020-03-04 09:50','2023-12-22 03:20','2024-03-24 07:40'])
    ranked = events.sort_values('EI30', ascending=False)
    first = [i for date in examples for i in events.index[events.start == date]]
    ranked = pd.concat([events.loc[first], ranked.drop(first)])
    options = [(f'{r.start:%Y-%m-%d %H:%M} · {r.mm:.1f} mm · EI₃₀ {r.EI30:.1f}', r.Index)
               for r in ranked.itertuples()]
    select = w.Dropdown(options=options, description='Storm', layout=w.Layout(width='470px'))
    def slider(name, value):
        return w.IntSlider(description=name, value=value, max=50, step=5, continuous_update=False,
                           style={'description_width':'initial'})
    a, b = slider('Within (%)',25), slider('Between (%)',0)
    def update(key, within, between):
        table, series = evaluate(events, depths, transform, within, between)
        r = table.loc[key]
        fig = overview(depths[key], series[key], f'{r.start:%d %b %Y}  ·  Shading marks the peak half hour')
        plt.show()
        plt.close(fig)
        annual = table.groupby(table.start.dt.year)[['EI30','EI30_new']].sum()
        print(f'Energy {r.energy:.2f} → {r.energy_new:.2f} MJ/ha  |  '
              f'Eligible {r.eligible} → {r.eligible_new}  |  '
              f'Mean R {annual.EI30.mean():.1f} → {annual.EI30_new.mean():.1f} '
              f'({annual.EI30_new.sum()/annual.EI30.sum()-1:+.1%})')
        display(annual.rename(columns={'EI30':'Reference R','EI30_new':'Scenario R'}).rename_axis('Year').round(1))
    output = w.interactive_output(update, dict(key=select,within=a,between=b))
    display(w.VBox([select,w.HBox([a,b]),output]))
    return a,b


def baseline_menu(root):
    choices = [('Montefrio · supplied Explore 2 example', None)]
    for path in sorted((root/'iMPACT-Explore'/'results').glob('Montefrio_Baseline_*'), reverse=True):
        if (path/'summary.csv').is_file():
            choices.append((path.name,path))
    menu = w.Dropdown(options=choices,description='Baseline',layout=w.Layout(width='95%'))
    display(menu)
    return menu


def baseline(root, folder):
    if folder is None:
        run = load_reference(root, root/'Case_studies'/SITE)
        return dict(source=run.source, R=run.R, area_ha=run.valid.sum()*run.ha,
                    baseline_t_yr=np.nansum(run.A)*run.ha)
    summary = pd.read_csv(folder/'summary.csv')
    if len(summary)!=1 or summary.site.iloc[0]!=SITE:
        raise ValueError('Choose a Montefrio baseline.')
    data = summary.iloc[0][['R','area_ha','baseline_t_yr']].astype(float)
    if not np.isfinite(data).all() or (data<=0).any():
        raise ValueError('Check area, R and baseline mass.')
    return dict(source=folder.name, **data.to_dict())


def export(root, settings, table, monthly, annual, rain, series):
    button = w.Button(description='Save scenario', icon='save')
    out = w.Output()
    @out.capture(clear_output=True)
    def save(_):
        path = root/'iMPACT-Explore'/'results'/pd.Timestamp.now().strftime('Montefrio_Rain_%Y%m%d_%H%M%S_%f')
        path.mkdir(parents=True)
        pd.DataFrame([dict(record=FILE, minutes=STEP, **settings)]).to_csv(path/'summary.csv',index=False)
        table.to_csv(path/'storms.csv',index=False)
        annual.to_csv(path/'annual.csv')
        monthly.to_csv(path/'monthly.csv')
        paired = paired_series(rain, table, series)
        paired.to_csv(path/'rain.csv.gz',index_label='datetime')
        print('Saved in',path)
    button.on_click(save)
    display(button,out)
    return button
