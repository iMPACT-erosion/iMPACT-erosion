"""Monthly weather experiments for iMPACT-Start 1."""
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gamma, norm
from IPython.display import display


def read_weather(folder):
    columns = []
    for label in ('Rain','Temp'):
        path = folder / 'climate' / f'Daily_{label}_1996_2021.xlsx'
        table = pd.read_excel(path,parse_dates=['date']).set_index('date')
        if table.index.hasnans or not table.index.is_unique:
            raise ValueError(f'Check dates in {path.name}.')
        columns.append(pd.to_numeric(table[label.lower()], errors='coerce'))
    raw = pd.concat(columns,axis=1).sort_index().asfreq('D')
    # Explicit screening rule for this teaching record, not a global climate limit.
    flagged = ~raw.temp.between(-30,55) & raw.temp.notna()
    raw.loc[flagged,'temp'] = np.nan
    raw.loc[raw.rain<0,'rain'] = np.nan
    print(f'{flagged.sum()} temperatures outside the teaching range were marked missing.')
    return raw


def parameters(raw):
    rows = []
    for m in range(1,13):
        group = raw[raw.index.month==m]
        observed = group.rain.dropna()
        wet = observed[observed>0]
        if len(wet)<2 or group.temp.count()<2:
            raise ValueError(f'Too few observations in month {m}.')
        shape,_,scale = gamma.fit(wet,floc=0)
        rows.append((m,group.temp.mean(),group.temp.std(),len(wet)/len(observed),shape,scale))
    return pd.DataFrame(rows,columns=['month','mean','sd','p_wet','shape','scale']).set_index('month')


def weather_lab(raw,params,fill):
    month = w.IntSlider(description='Month',min=1,max=12,value=1,continuous_update=False)
    seed = w.IntSlider(description='Seed',min=1,max=100,value=42,continuous_update=False)
    shift = w.FloatSlider(description='Shift (°C)',min=-5,max=5,value=0,step=.5,continuous_update=False)
    stretch = w.FloatSlider(description='Rain scale',min=.5,max=2,value=1,step=.1,continuous_update=False)
    def update(m,seed_value,shift_c,scale_factor):
        p = params.loc[m]
        completed = fill(raw,params,seed_value)
        part = raw.loc[raw.index.month==m]
        fig,axes = plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
        for ax,sample,dist,title in [
            (axes[0],part.temp.dropna(),norm(p['mean'],p.sd),'Daily temperature (°C)'),
            (axes[1],part.rain[part.rain>0],gamma(p['shape'],scale=p.scale),'Wet-day rain (mm)')]:
            ax.hist(sample,bins=22,density=True,color='#74b4af')
            x = np.linspace(max(sample.min(),.01) if ax==axes[1] else sample.min(),sample.max(),200)
            ax.plot(x,dist.pdf(x),color='#934720',lw=2,label='Fit')
            trial = (norm(p['mean']+shift_c,p.sd) if ax==axes[0]
                     else gamma(p['shape'],scale=p.scale*scale_factor))
            ax.plot(x,trial.pdf(x),color='#233452',ls='--',label='Trial')
            ax.legend()
            ax.set(xlabel=title,ylabel='Density')
        plt.show()
        plt.close(fig)
        selected = (raw.index.month==m)&raw.rain.isna()
        print(f'Wet-day probability {p.p_wet:.1%} | {selected.sum()} missing dates | '
              f'{completed.loc[selected,"rain"].sum():.1f} mm generated for this month across all years')
    display(w.HBox([month,seed]),w.HBox([shift,stretch]),
            w.interactive_output(update,dict(m=month,seed_value=seed,shift_c=shift,scale_factor=stretch)))
    return seed


def save_weather(path,raw,filled,seed):
    path.mkdir(parents=True)
    for label in ('Rain','Temp'):
        key = label.lower()
        table = filled[[key]].copy()
        table['generated'] = raw[key].isna()
        table.to_excel(path/f'Daily_{label}_1996_2021_fill.xlsx',index_label='date')
    pd.DataFrame([dict(seed=seed,missing_rain=raw.rain.isna().sum(),
                       missing_temp=raw.temp.isna().sum())]).to_csv(path/'summary.csv',index=False)
