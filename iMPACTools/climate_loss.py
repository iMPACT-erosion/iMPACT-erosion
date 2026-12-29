"""Input checks, seasonal plots and raster export for iMPACT-Explore 5."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display
from . import rainfall_bias as bias
from . import rainfall_scenarios as rain
from .management import MONTHS
from .catchment_maps import read_aligned_maps, cell_area_ha, save_maps, write_layer
from .scenario_baseline import load_reference, _check_units
from .erosivity import catalogue


def fit_daily(reference, raw):
    factor = reference.mean() / raw.mean()
    # Pair ranks of positive daily depths. The experiment preserves dry days.
    x, counts = np.unique(raw[raw > 0], return_counts=True)
    y = np.sort(reference[reference > 0])
    assert len(y) == counts.sum()
    targets = np.add.reduceat(y, np.cumsum(counts) - counts) / counts
    return dict(factor=factor, x=np.r_[0., x], y=np.r_[0., targets])


def map_daily(depth, fit):
    x, y = fit['x'], fit['y']
    inside = np.interp(depth, x, y)
    return np.where(depth > x[-1], depth * y[-1] / x[-1], inside)


def choose(root):
    base = rain.baseline_menu(root)
    folder = root/'iMPACT-Explore'/'results'
    choices = [('Rebuild Explore 4 · default experiment', None)]
    for pattern in ['Montefrio_Bias_*','Montefrio_Rain_*']:
        choices.extend((p.name,p) for p in sorted(folder.glob(pattern),reverse=True) if p.is_dir())
    climate = w.Dropdown(options=choices,description='Rain',layout=w.Layout(width='95%'))
    calendars = [('November–February · 75% ground cover',None)]
    for p in sorted((root/'iMPACT-Start'/'results').glob('Montefrio_CP_*/calendar.csv'),reverse=True):
        calendars.append((p.parent.name,p))
    cover = w.Dropdown(options=calendars,description='Calendar',layout=w.Layout(width='95%'))
    display(climate,cover)
    return base,climate,cover


def landscape(root, folder):
    if folder is None:
        return load_reference(root,root/'Case_studies'/'Montefrio')
    info = rain.baseline(root,folder)
    row = pd.read_csv(folder/'summary.csv').iloc[0]
    _check_units(folder,{'baseline.tif':'t/ha/yr','K.tif':'t ha h / (ha MJ mm)',
                         'LS.tif':'dimensionless'},'Montefrio')
    layers,grid = read_aligned_maps(folder, dict(A='baseline.tif',K='K.tif',LS='LS.tif'))
    ha = cell_area_ha(grid)
    A,K,LS = (layers[k] for k in ('A','K','LS'))
    valid = np.isfinite(A)
    if not (0<row.C<=1 and 0<row.P<=1 and np.all(A[valid]>=0)
            and np.allclose(A,row.R*K*LS*row.C*row.P,equal_nan=True,rtol=1e-5)
            and np.isclose(valid.sum()*ha,info['area_ha'])
            and np.isclose(np.nansum(A)*ha,info['baseline_t_yr'],rtol=1e-5)):
        raise ValueError('Check the full Explore 2 baseline, factors and footprint.')
    return SimpleNamespace(**layers,grid=grid,ha=ha,valid=valid,C=row.C,P=row.P,R=row.R,
                           site='Montefrio',source=folder.name)


def calendar(path):
    if path is None:
        return np.where(np.isin(np.arange(1,13),[11,12,1,2]),1-.9*.75,1.)
    table = pd.read_csv(path,index_col='month')
    ratios = table.ratio.reindex(MONTHS).to_numpy()
    if not (len(table)==12 and np.isfinite(ratios).all() and (ratios>0).all() and (ratios<=1).all()):
        raise ValueError('Select a complete Start 9 calendar with positive monthly ratios.')
    return ratios/ratios.max()


def climate(root, folder):
    if folder is not None and folder.name.startswith('Montefrio_Bias_'):
        meta = pd.read_csv(folder/'summary.csv')
        if len(meta)!=1 or meta.minutes.iloc[0]!=10 or meta.test_years.iloc[0]!='2023-2024':
            raise ValueError('Select an Explore 4 comparison for 2023–24.')
        frames = [pd.read_csv(folder/(key+'.csv.gz'),index_col='datetime',parse_dates=['datetime'])
                  for key in ('validation','scenario')]
        archived = pd.read_csv(folder/'annual_R.csv',index_col=['experiment','year'])
    else:
        pair,_ = bias.load(root,folder)
        train = pair.reference_mm.loc[:'2022']
        raw = bias.model(train,.75,.6)
        fitted = fit_daily(bias.daily(train),bias.daily(raw))
        frames = [bias.correct(pair[col].loc['2023':],fitted,map_daily,.75,.6) for col in pair]
        archived = None
    expected = pd.date_range('2023-01-01','2025-01-01',freq='10min',inclusive='left')
    result = {}
    for key,frame in zip(['validation','scenario'],frames):
        if (list(frame)!=bias.LABELS or not frame.index.equals(expected)
                or not np.isfinite(frame.values).all() or (frame.values<0).any()):
            raise ValueError('Expected complete paired ten-minute series for 2023–24.')
        for name in frame:
            events = catalogue(frame[name],10)
            if not events.bounded.all():
                raise ValueError('Check storm boundaries.')
            annual = events.groupby(events.start.dt.year).EI30.sum().reindex([2023,2024],fill_value=0)
            if archived is not None and not np.allclose(annual,archived.loc[key,name].reindex(annual.index)):
                raise ValueError('Storm sums differ from the saved Explore 4 annual R.')
            monthly = events.groupby(events.start.dt.month).EI30.sum().reindex(range(1,13),fill_value=0)/2
            result[name,key] = monthly.to_numpy()
    return result


def figure(monthly, totals, title):
    fig,(a,b) = plt.subplots(1,2,figsize=(11,3.55),width_ratios=[1.8,1],layout='constrained')
    x = np.arange(12)
    for i,c in enumerate(monthly.C):
        a.axvspan(i-.5,i+.5,color='#389568',alpha=.3*(1-c/monthly.C.max()))
    for dx,key,label,color in [(-.2,'R0','Historical','#245879'),(.2,'R1','Scenario','#c7562a')]:
        a.bar(x+dx,monthly[key],width=.39,label=label,color=color)
    a.set(xticks=x,xticklabels=MONTHS,ylabel='Monthly contribution to R')
    a.tick_params(axis='x',rotation=40)
    a.legend(ncol=2,frameon=False,loc='upper center')
    a.set_ylim(0,monthly[['R0','R1']].max().max()*1.32)
    bars = b.bar(['Baseline','Annual R\nonly','Seasonal\nexposure'],totals,
                 color=['#245879','#d9a146','#c7562a'])
    b.bar_label(bars,fmt='%.1f',padding=3)
    b.set(ylabel='Gross loss (t/yr)',ylim=(0,1.22*max(totals)),yticks=[])
    for ax in (a,b):
        ax.spines[['right','top']].set_visible(False)
    fig.suptitle(title, fontweight='bold', color='#203e55')
    return fig


def studio(simulate):
    opts = dict(method=w.Dropdown(description='Series',options=bias.LABELS),
                shift=w.IntSlider(description='Shift (mo)',min=-6,max=6,value=0,continuous_update=False),
                fixed=w.Checkbox(description='Keep annual R fixed',value=False),
                threshold=w.IntSlider(description='t/ha/yr',min=1,max=150,value=25,continuous_update=False))
    def update(**params):
        m,stats,A = simulate(**params)
        fig = figure(m,[stats[k] for k in ['baseline_t_yr','annual_only_t_yr','scenario_t_yr']],
                     'Montefrío   ·   Green shading marks lower soil exposure')
        plt.show()
        plt.close(fig)
        print(f"R {m.R0.sum():.1f} → {m.R1.sum():.1f}   |   Loss {stats['change_pct']:+.1f}%   |   "
              f"Above threshold {stats['before_ha']:.2f} → {stats['after_ha']:.2f} ha")
    out = w.interactive_output(update,opts)
    display(w.VBox([w.HBox([opts['method'],opts['shift']]),w.HBox([opts['fixed'],opts['threshold']]),out]))
    return opts


def save(path, base, monthly, stats, A, methods, sources):
    record = dict(site=base.site,baseline=base.source,R=base.R,C=base.C,P=base.P,
                  cell_ha=base.ha,area_ha=base.ha*base.valid.sum(),**stats,**sources)
    save_maps(path,base.grid,dict(baseline=base.A,scenario=A,change=A-base.A),record,'t/ha/yr')
    cross = (A>stats['threshold']).astype(float)-(base.A>stats['threshold']).astype(float)
    write_layer(path/'crossing.tif',base.grid,np.where(base.valid,cross,np.nan),base.site,'-1, 0, +1')
    monthly.to_csv(path/'monthly.csv',index_label='month')
    methods.to_csv(path/'methods.csv',index_label='method')
