"""Event calculations and interactive experiments for iMPACT-Start 6."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display

SOURCES = {
    'Montefrio · example · 10 min': ('Montefrio', 'Example_10min_rainfall_data_2020_2024.xlsx', 10),
    'SantaCruz · Córdoba · 15 min': ('SantaCruz', 'rain_15min_2016_2021_Cordoba.xlsx', 15),
    'SantaCruz · Córdoba · 10 min': ('SantaCruz', 'rain_10min_2022_2025_Cordoba.xlsx', 10),
}


def choose_record(root):
    options = {label: (path, step) for label, (site, file, step) in SOURCES.items()
               if (path := Path(root) / 'Case_studies' / site / 'climate' / file).is_file()}
    if not options:
        raise FileNotFoundError('Check the climate folders in Case_studies.')
    menu = w.Dropdown(options=options, description='Record', layout=w.Layout(width='410px'))
    display(menu)
    return menu


def read_record(path, minutes):
    data = pd.read_excel(path, usecols=['datetime', 'rain'])
    data.index = pd.to_datetime(data.datetime)
    rain = pd.to_numeric(data.rain, errors='raise').sort_index()
    if rain.index.hasnans or not rain.index.is_unique or (rain < 0).any() or np.isinf(rain).any():
        raise ValueError('Check timestamps, duplicates and rainfall depths.')
    full = pd.date_range(f'{rain.index[0].year}-01-01', f'{rain.index[-1].year+1}-01-01',
                         freq=f'{minutes}min', inclusive='left')
    if not rain.index.isin(full).all():
        raise ValueError('Check the recording interval.')
    return rain.reindex(full)


def storm(depth, minutes):
    """Fixed intervals in mm. Short storms are surrounded by dry intervals."""
    p = np.asarray(depth, dtype=float)
    if minutes not in (5, 10, 15) or p.ndim != 1 or not p.size or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Use non-negative, complete 5, 10 or 15 minute depths.')
    intensity = p * 60 / minutes
    energy = float(np.sum(.29 * (1 - .72 * np.exp(-.05 * intensity)) * p))
    # Uniform rate within each bin permits a 15-minute window on a 10-minute grid.
    five = np.repeat(p / (minutes // 5), minutes // 5)
    peak15 = np.convolve(five, np.ones(3)).max()
    n = 30 // minutes
    rolling = np.convolve(p, np.ones(n))
    start = int(rolling.argmax()) - n + 1
    i30 = float(rolling.max() / .5)
    eligible = p.sum() >= 12.7 - 1e-10 or peak15 >= 6.35 - 1e-10
    return dict(mm=float(p.sum()), energy=energy, I30=i30, EI30=energy*i30 if eligible else 0.,
                peak_start=max(0, start), eligible=bool(eligible))


def catalogue(rain, minutes):
    """Require six observed dry hours either side. Never join storms across gaps."""
    n = 360 // minutes
    values = rain.to_numpy()
    wet = np.flatnonzero(values > 0)
    missing = np.r_[0, np.cumsum(~np.isfinite(values))]
    cuts = np.flatnonzero((np.diff(wet) > n) | (np.diff(missing[wet]) > 0)) + 1
    records = []
    for group in np.split(wet, cuts):
        if not len(group):
            continue
        a, b = group[0], group[-1] + 1
        bounded = a >= n and b+n <= len(values) and missing[b+n] == missing[a-n]
        records.append(dict(start=rain.index[a], last=rain.index[b-1], bounded=bool(bounded),
                            **storm(values[a:b], minutes)))
    return pd.DataFrame(records, columns=['start','last','bounded','mm','energy','I30',
                                          'EI30','peak_start','eligible'])


def _hyetograph(ax, p, minutes, title):
    info = storm(p, minutes)
    x = np.arange(len(p)) * minutes
    left = info['peak_start'] * minutes
    ax.axvspan(left, left+30, color='#f7c265', alpha=.45)
    ax.bar(x, p * 60 / minutes, width=minutes*.91, align='edge', color='#176b86')
    ax.set(title=title, xlabel='Minutes from start', ylabel='Intensity (mm/h)')
    ax.spines[['right','top']].set_visible(False)
    ax.text(.98, .96, f"I₃₀ = {info['I30']:.1f} mm/h\nEI₃₀ = {info['EI30']:.1f}",
            transform=ax.transAxes, ha='right', va='top', bbox=dict(fc='white', ec='none', alpha=.9))


def compare_storms(share=75):
    """Redistribute 24 mm within two hours, preserving the daily total."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True, layout='constrained')
    for ax, fraction in zip(axes, [.25, share / 100]):
        p = np.full(12, 24 * (1-fraction) / 9)
        p[3:6] = 24 * fraction / 3
        _hyetograph(ax, p, 10, f'24 mm  ·  {fraction:.0%} in minutes 30–60')
        ax.set_ylim(0, 52)
    return fig


def experiment():
    def update(share):
        fig = compare_storms(share)
        plt.show()
        plt.close(fig)
    slider = w.IntSlider(value=75, min=25, max=100, step=5, description='Share (%)',
                         continuous_update=False)
    display(slider, w.interactive_output(update, dict(share=slider)))
    return slider


def inspect_events(rain, minutes, events):
    ranked = events.sort_values('EI30', ascending=False)
    if ranked.empty:
        print('No fully bounded erosive storms.')
        return
    menu = w.Dropdown(description='Storm', layout=w.Layout(width='440px'),
                      options=[(f'{r.start:%Y-%m-%d %H:%M}  ·  {r.mm:.1f} mm', i)
                               for i, r in ranked.iterrows()])
    def update(key):
        row = ranked.loc[key]
        p = rain.loc[row.start:row['last']].to_numpy()
        fig, ax = plt.subplots(figsize=(9, 3), layout='constrained')
        _hyetograph(ax, p, minutes, f'{row.start:%d %b %Y}  ·  E = {row.energy:.2f} MJ/ha')
        plt.show()
        plt.close(fig)
        print(f"Share of retained EI30 across this record: {row.EI30 / ranked.EI30.sum():.1%}")
    display(menu, w.interactive_output(update, dict(key=menu)))
    return menu


def annual_plot(table):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), layout='constrained')
    for ax, field, title in zip(axes, ['rain_mm','EI30_sum'], ['Recorded rain (mm)', 'Retained EI₃₀ (MJ mm ha⁻¹ h⁻¹)']):
        ax.bar(table.index, table[field], color=np.where(table.usable, '#176b86', '#b6bec2'))
        ax.set(xticks=table.index, title=title)
        ax.spines[['right','top']].set_visible(False)
    plt.show()
    plt.close(fig)


def log_energy(intensity):
    """USLE metric energy per mm. Dry intervals contribute zero energy."""
    i = np.asarray(intensity, dtype=float)
    if not np.isfinite(i).all() or (i < 0).any():
        raise ValueError('Use finite non-negative intensities in mm/h.')
    e = .119 + .0873 * np.log10(np.where(i > 0, i, 1.))
    return np.where(i == 0, 0., np.where(i > 76, .283, np.maximum(0., e)))


def paired_energy(rain, minutes, events):
    """Preserve the original event windows, eligibility and I30."""
    rows = []
    for event in events.itertuples():
        p = rain.loc[event.start:event.last].to_numpy()
        rows.append(np.dot(p, log_energy(p * 60 / minutes)))
    return events.assign(energy_log=rows, EI30_log=np.where(
        events.eligible, np.asarray(rows) * events.I30, 0.))


def energy_lab(annual, paired):
    dial = w.FloatSlider(description='Rate (mm/h)', min=.1, max=120, step=.1,
                         value=10, continuous_update=False)
    usable = annual.loc[annual.usable]

    def show(rate):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
        x = np.linspace(.1, 120, 1200)
        for label, fn, color in [('Brown–Foster', lambda i: .29*(1-.72*np.exp(-.05*i)), '#116b74'),
                                 ('Logarithmic', log_energy, '#b65020')]:
            a.plot(x, fn(x), label=f'{label} · {fn(rate):.3f}', color=color)
            a.scatter(rate, fn(rate), color=color)
        a.set(xlabel='Intensity (mm/h)', ylabel='Unit energy (MJ/ha/mm)', title='One millimetre of rain')
        a.legend(loc='lower right')
        if usable.empty and paired.empty:
            b.text(.5, .5, 'No usable years or retained storms', ha='center', transform=b.transAxes)
            b.set_axis_off()
        elif usable.empty:
            top = paired.nlargest(5, 'EI30')
            pos = np.arange(len(top))
            b.bar(pos-.19, top.EI30, .38, color='#116b74')
            b.bar(pos+.19, top.EI30_log, .38, color='#b65020')
            b.set(xticks=pos, title='No usable years · individual storms',
                  ylabel='Storm EI₃₀ (MJ mm ha⁻¹ h⁻¹)')
            b.set_xticklabels(top.start.dt.strftime('%Y-%m-%d %H:%M'), rotation=30,
                              ha='right', fontsize=8)
        else:
            for shift, col, color in [(-.19, 'annual_R', '#116b74'), (.19, 'R_log', '#b65020')]:
                b.bar(usable.index + shift, usable[col], .38, color=color)
            b.set(xticks=usable.index, title='Same storms and usable years',
                  ylabel='Annual EI₃₀ (MJ mm ha⁻¹ h⁻¹)')
        plt.show()
        plt.close(fig)
    display(dial, w.interactive_output(show, dict(rate=dial)))
    return dial


def export_tables(root, source, minutes, events, annual, daily):
    choice = w.Dropdown(description='Export R', options=['Brown-Foster', 'Logarithmic']
                        if 'R_log' in annual else ['Brown-Foster'])
    button = w.Button(description='Save CSV files', icon='save')
    out = w.Output()
    @out.capture(clear_output=True)
    def save(_):
        model = choice.value
        path = Path(root) / 'iMPACT-Start' / 'results' / pd.Timestamp.now().strftime(f'R_{model}_%Y%m%d_%H%M%S_%f')
        storms = events.assign(energy_BF=events.energy, EI30_BF=events.EI30)
        years = annual.assign(R_BF=annual.annual_R, EI30_sum_BF=annual.EI30_sum)
        if model == 'Logarithmic':
            storms = storms.assign(energy=events.energy_log, EI30=events.EI30_log)
            years = years.assign(annual_R=annual.R_log, EI30_sum=annual.EI30_sum_log)
        path.mkdir(parents=True)
        storms.assign(source=source.name, minutes=minutes, equation=model).to_csv(path/'storms.csv', index=False)
        years.assign(source=source.name, minutes=minutes, equation=model).to_csv(path/'annual.csv')
        daily.to_csv(path/'Montefrio_daily_MFI.csv')
        print('Saved in', path)
    button.on_click(save)
    display(choice, button, out)
    return button
