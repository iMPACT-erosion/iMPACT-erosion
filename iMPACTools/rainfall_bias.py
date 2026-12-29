"""Paired ten-minute experiments for iMPACT-Explore 4."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display
from . import rainfall_scenarios as previous
from .erosivity import catalogue

LABELS = ['Reference', 'Raw', 'Mean', 'Mapped']
COLORS = ['#243f56', '#c65632', '#b38416', '#137b72']


def redistribute(p, peak_start, within, between, scale):
    depth = p * (1 + between / 100 * scale)
    peak = slice(peak_start, peak_start + 3)
    fraction = within / 100
    result = depth * (1 - fraction)
    result[peak] += fraction * depth.sum() * depth[peak] / depth[peak].sum()
    return result


def choose(root):
    options = [('Rebuild Explore 3 · Within 25% · Between 15%', None)]
    for folder in sorted((root/'iMPACT-Explore'/'results').glob('Montefrio_Rain_*'), reverse=True):
        if all((folder/f).is_file() for f in ('rain.csv.gz','summary.csv')):
            options.append((folder.name, folder))
    menu = w.Dropdown(options=options, description='Input', layout=w.Layout(width='95%'))
    display(menu)
    return menu


def load(root, folder):
    if folder is None:
        rain, events, depths = previous.inputs(root)
        table, series = previous.evaluate(events, depths, redistribute, 25, 15)
        pair = previous.paired_series(rain, table, series)
        meta = dict(within=25, between=15, source='Rebuilt')
    else:
        summary = pd.read_csv(folder/'summary.csv')
        if len(summary)!=1 or summary.record.iloc[0]!=previous.FILE or summary.minutes.iloc[0]!=10:
            raise ValueError('Select a Montefrio Explore 3 export.')
        meta = dict(within=summary.within.iloc[0], between=summary.between.iloc[0], source=folder.name)
        pair = pd.read_csv(folder/'rain.csv.gz', index_col='datetime', parse_dates=['datetime'])
    expected = pd.date_range('2020-01-01','2025-01-01',freq='10min',inclusive='left')
    if (list(pair)!=['reference_mm','scenario_mm'] or not pair.index.equals(expected)
            or not np.isfinite(pair.values).all() or (pair.values<0).any()):
        raise ValueError('Expected paired, complete ten-minute depths for 2020–24.')
    monthly = pair.groupby(pair.index.to_period('M')).sum()
    if not np.allclose(monthly.reference_mm, monthly.scenario_mm, atol=1e-8, rtol=0):
        raise ValueError('Check the monthly balance of the Explore 3 export.')
    return pair, meta


def daily(series):
    return series.resample('D').sum()


def model(series, exponent, smooth):
    # The complete input grid starts at midnight. Six bins form one clock hour.
    hours = series.to_numpy().reshape(-1,6)
    blurred = (1-smooth)*hours + smooth*hours.mean(axis=1, keepdims=True)
    total = daily(series).to_numpy()
    gain = 0.8 * (np.where(total>0, total, 10)/10)**(exponent-1)
    return pd.Series(blurred.ravel()*np.repeat(gain,144), index=series.index)


def correct(series, fit, mapping, exponent, smooth):
    raw = model(series, exponent, smooth)
    x = daily(raw).to_numpy()
    mapped = mapping(x, fit)
    gain = np.divide(mapped, x, out=np.zeros_like(x), where=x>0)
    return pd.DataFrame(dict(Reference=series, Raw=raw, Mean=raw*fit['factor'],
                             Mapped=raw*np.repeat(gain,144)))


def diagnostics(frame):
    days = daily(frame)
    annual = pd.DataFrame(index=pd.Index(sorted(days.index.year.unique()), name='year'))
    rows = []
    for name in frame:
        events = catalogue(frame[name], 10)
        if not events.bounded.all():
            raise ValueError('A storm touches the record boundary. Check the dry buffer.')
        totals = events.groupby(events.start.dt.year).EI30.sum()
        annual[name] = totals.reindex(annual.index, fill_value=0)
        wet = days[name][days[name]>=1-1e-10]
        rows.append([days[name].mean(),100*len(wet)/len(days),wet.quantile(.95),
                     events.I30.max(),events.eligible.sum(),annual[name].mean()])
    return pd.DataFrame(rows,index=frame.columns,columns=[
        'mm/day','Wet %','Wet P95','Max I30','Retained','Mean R']), annual


def figure(scores, title):
    fig, axes = plt.subplots(1,3,figsize=(11,3.3),layout='constrained')
    for ax,field,label in zip(axes,['mm/day','Wet P95','Mean R'],
                               ['Daily mean (mm)','Wet-day P95 (mm)','Mean annual R']):
        values = scores[field]
        bars = ax.bar(LABELS, values, color=COLORS, width=.7)
        ax.bar_label(bars, fmt='%.2f' if field!='Mean R' else '%.0f', padding=3)
        ax.axhline(values.iloc[0], color=COLORS[0], lw=1, ls=':')
        ax.set(title=label, ylim=(0, max(values)*1.23), yticks=[])
        ax.spines[['left','right','top']].set_visible(False)
    fig.suptitle(title, fontweight='bold', color=COLORS[0])
    return fig


def experiment(train, fit_daily, mapping):
    exponent = w.FloatSlider(description='Exponent', min=.6, max=1, step=.05,
                             value=.75, continuous_update=False)
    smooth = w.IntSlider(description='Smooth %', min=0, max=100, step=10,
                         value=60, continuous_update=False)
    def update(power, percent):
        raw = model(train, power, percent/100)
        fitted = fit_daily(daily(train), daily(raw))
        frame = correct(train, fitted, mapping, power, percent/100)
        scores, _ = diagnostics(frame)
        fig = figure(scores, 'Montefrío   ·   Training years 2020–22   |   Which errors survive correction?')
        plt.show()
        plt.close(fig)
        display(scores.round(3))
    out = w.interactive_output(update, dict(power=exponent, percent=smooth))
    display(w.VBox([w.HBox([exponent, smooth]), out]))
    return exponent, smooth


def inspect(frame):
    days = daily(frame)
    choices = [(f'{i:%d %b %Y} · {d:.2f} mm', i) for i,d in days.Reference.nlargest(30).items()]
    day = w.Dropdown(options=choices,description='Day')
    method = w.ToggleButtons(options=LABELS[1:],value='Mapped')
    def draw(date, name):
        part = frame.loc[date:date+pd.Timedelta(minutes=1430)]
        fig, axes = plt.subplots(2,1,figsize=(10,4),sharex=True,sharey=True,layout='constrained')
        for ax, column in zip(axes,['Reference',name]):
            p = part[column].to_numpy()
            peak = np.convolve(p,np.ones(3),'valid').max()*2
            ax.bar(np.arange(144)/6,p*6,width=.15,align='edge',color=COLORS[LABELS.index(column)])
            ax.set(title=f'{column} · {p.sum():.2f} mm · peak within day {peak:.1f} mm/h',
                   ylabel='mm/h',xlim=(0,24),xticks=np.arange(0,25,2))
        axes[1].set_xlabel('Hour of day')
        plt.show()
        plt.close(fig)
    display(day,method,w.interactive_output(draw,dict(date=day,name=method)))


def export(root, metadata, fit, frames, scores, years):
    button = w.Button(description='Save comparison',icon='save')
    out = w.Output()
    @out.capture(clear_output=True)
    def save(_):
        path = root/'iMPACT-Explore'/'results'/pd.Timestamp.now().strftime('Montefrio_Bias_%Y%m%d_%H%M%S_%f')
        path.mkdir(parents=True)
        pd.DataFrame([dict(**metadata,mean_factor=fit['factor'])]).to_csv(path/'summary.csv',index=False)
        pd.DataFrame(dict(raw_mm=fit['x'],reference_mm=fit['y'])).to_csv(path/'mapping.csv',index=False)
        pd.concat(scores,names=['experiment','method']).to_csv(path/'scores.csv')
        pd.concat(years,names=['experiment','year']).to_csv(path/'annual_R.csv')
        for key, frame in frames.items():
            frame.to_csv(path/(key+'.csv.gz'), index_label='datetime')
        print('Saved in',path)
    button.on_click(save)
    display(button,out)
    return button
