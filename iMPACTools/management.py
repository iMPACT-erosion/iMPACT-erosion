"""Management experiments and scenario exchange for iMPACT-Start 9 and 10."""
from calendar import month_abbr
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from .erosivity import read_record, catalogue
from .catchment_maps import save_maps, plot_maps

MONTHS = list(month_abbr)[1:]
PRACTICES = {'Up and down slope': 1., 'Contouring': None, 'Contour strips': .35,
             'Terraces': .15, 'Custom P': None}
PRESETS = {'Orchard inter-row': (.20, 0, 75), 'Bare fallow': (1., 0, 0),
           'Annual crop': (.40, 50, 30), 'Pasture': (.10, 60, 70),
           'Woodland': (.05, 80, 85)}


def example_events(root):
    path = root / 'Case_studies' / 'Montefrio' / 'climate' / 'Example_10min_rainfall_data_2020_2024.xlsx'
    rain = read_record(path, 10)
    if rain.isna().any():
        raise ValueError('Check the complete Montefrio example before computing seasonal weights.')
    events = catalogue(rain, 10)
    kept = events.loc[events.bounded & events.eligible]
    if kept.empty:
        raise ValueError('No usable storms in the teaching record.')
    return kept


def management_lab(model):
    def slider(name, value, low, high, step):
        return w.FloatSlider(description=name, value=value, min=low, max=high, step=step,
                             continuous_update=False, style={'description_width':'105px'})
    def menu(label, names):
        return w.Dropdown(description=label, options=names, style={'description_width':'105px'},
                          layout=w.Layout(width='320px'))
    preset = menu('Load example', list(PRESETS))
    controls = dict(base=slider('Initial ratio', .20, .01, 1, .01),
                    canopy=slider('Canopy (%)', 0, 0, 100, 5),
                    ground=slider('Ground (%)', 75, 0, 100, 5),
                    start=menu('First month', [(name,i) for i,name in enumerate(MONTHS,1)]),
                    duration=w.IntSlider(description='Months', min=0, max=12, value=4,
                                         continuous_update=False, style={'description_width':'105px'}),
                    practice=menu('Practice',list(PRACTICES)),
                    grade=slider('Slope (%)', 10, 1, 24, .5),
                    custom=slider('Custom P', .7, .05, 1, .05))
    controls['start'].value = 11

    def load(change):
        for key,value in zip(('base','canopy','ground'), PRESETS[change['new']]):
            controls[key].value = value
    preset.observe(load, names='value')

    def update(**settings):
        controls['grade'].disabled = settings['practice'] != 'Contouring'
        controls['custom'].disabled = settings['practice'] != 'Custom P'
        result = model(**settings)
        table, C, P = result
        fig, (a,b) = plt.subplots(1,2,figsize=(10,3.3),layout='constrained',
                                  gridspec_kw={'width_ratios':[1.45,1]})
        a.bar(MONTHS, table.weight*100, color=np.where(table.protected,'#147765','#d7ad74'))
        a.tick_params(axis='x', labelrotation=55)
        a.set(title='Green marks the chosen months',ylabel='Share of event erosivity (%)')
        ratios = np.array([1,C/settings['base'],P,C*P/settings['base']])
        bars = b.barh(['Initial','Cover only','Practice only','Both'],100*ratios,
                      color=['#9d7347','#147765','#38709a','#183c50'])
        b.bar_label(bars,fmt='%.1f%%',padding=3)
        b.set(xlim=(0,130),xticks=[],title='Loss remaining')
        b.invert_yaxis()
        for ax in (a,b):
            ax.spines[['top','right']].set_visible(False)
        plt.show()
        plt.close(fig)
        print(f'C = {C:.4f} | P = {P:.2f} | C × P = {C*P:.4f} | Reduction = {1-ratios[-1]:.1%}')
    out = w.interactive_output(update,controls)
    rows = [(preset,controls['base'])] + [(controls[a],controls[b]) for a,b in
            [('canopy','ground'),('start','duration'),('practice','grade')]]
    display(w.VBox([w.HBox(row) for row in rows] + [controls['custom'],out]))
    return controls


def show_management(initial, trial, cell_ha):
    avoided = initial-trial
    limit = np.nanpercentile(initial,98)
    plot_maps([(initial,'Initial loss (t/ha/yr)','YlOrRd',0,limit),
               (trial,'With management (t/ha/yr)','YlOrRd',0,limit),
               (avoided,'Avoided loss (t/ha/yr)','YlGn',0,limit)])
    before, after = [np.nansum(x)*cell_ha for x in (initial,trial)]
    print(f'{before:,.1f} → {after:,.1f} t/yr | Avoided {before-after:,.1f} t/yr ({1-after/before:.1%})')


def save_management(destination, grid, calendar, record, initial, trial):
    save_maps(destination, grid, dict(initial=initial, managed=trial, avoided=initial-trial),
              record, units='t/ha/yr')
    calendar.to_csv(destination/'calendar.csv', index_label='month')


def choose_management(root, case):
    menu = w.Dropdown(description='C and P', layout=w.Layout(width='90%'))
    def update(change=None):
        runs = sorted((root / 'iMPACT-Start' / 'results').glob(case.value+'_CP_*/summary.csv'), reverse=True)
        menu.options = [('Manual values',None)] + [(p.parent.name,p) for p in runs]
        menu.index = 0
    update()
    case.observe(update,names='value')
    display(menu)
    return menu


def load_management(path, site, ls_source, rain):
    row = pd.read_csv(path).iloc[0]
    if row.site != site:
        raise ValueError('Select a management run for the current site.')
    if row.LS_source != ls_source or not np.isclose(row.R, rain):
        print('R or LS differs from the saved run. Only C and P are transferred.')
    print(f'Loaded {path.parent.name} | C = {row.C:.5f} | P = {row.P:.3f}')
    return float(row.C), float(row.P)
