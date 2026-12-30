"""Sample checks, teaching controls and exports for iMPACT-Start 7."""
from pathlib import Path
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from .soil_texture import structure_code_calculator, permeability_code_calculator

STRUCTURE = ['Very fine granular', 'Fine granular', 'Medium or coarse granular',
             'Blocky, platy or massive']
PERMEABILITY = ['Rapid', 'Moderately rapid', 'Moderate', 'Moderately slow', 'Slow', 'Very slow']
UNIT = 't ha h / (ha MJ mm)'


def read_samples(folder):
    """Retain every row for audit. Allow one percentage point of rounding."""
    frame = pd.read_excel(Path(folder) / 'soil/soil_texture.xls')
    fields = ['X', 'Y', 'silt', 'clay', 'sand', 'OC']
    frame[fields] = frame[fields].apply(pd.to_numeric, errors='coerce')
    texture = frame[['silt', 'clay', 'sand']]
    total = texture.sum(axis=1, min_count=3)
    frame['texture_sum'] = total
    frame['status'] = np.select([
        frame.ID.isna() | frame.ID.duplicated(keep=False),
        ~np.isfinite(frame[['X', 'Y']]).all(axis=1),
        total.isna(), ~np.isfinite(frame.OC),
        (texture < 0).any(axis=1) | (texture > 100).any(axis=1) |
        ((total-100).abs() > 1) | (frame.silt+frame.clay > 100),
        ~frame.OC.between(0, 100), frame.silt > 70],
        ['Check ID', 'Check location', 'Missing texture', 'Missing OC',
         'Check fractions', 'Check OC', 'Outside equation'], default='Ready')
    samples = frame.loc[frame.status == 'Ready'].copy()
    if len(samples) < 2:
        raise ValueError('Two usable samples are needed for the comparison.')
    for name, classify in [('S', structure_code_calculator), ('Pclass', permeability_code_calculator)]:
        samples[name] = [classify(s, c) for s, c in zip(samples.silt, samples.clay)]
    return frame, samples


def _slider(label, value, maximum, step=1):
    return w.FloatSlider(description=label, min=0, max=maximum, value=value,
                         step=step, continuous_update=False, style={'description_width':'105px'})


def _codes(label, names, value):
    return w.Dropdown(description=label, value=value, style={'description_width':'105px'},
                      options=[(f'{n} · {name}', n) for n, name in enumerate(names, 1)],
                      layout=w.Layout(width='370px'))


def soil_lab(equation):
    controls = dict(silt=_slider('Silt (%)', 40, 70), clay=_slider('Clay (%)', 20, 100),
                    vfs=_slider('VFS (%)', 0, 30), om=_slider('OM (%)', 2, 4, .1),
                    structure=_codes('Structure', STRUCTURE, 3),
                    permeability=_codes('Permeability', PERMEABILITY, 4))
    initial = {key: obj.value for key, obj in controls.items()}
    reference = sum(equation(**initial))

    def show(silt, clay, vfs, om, structure, permeability):
        sand = 100 - silt - clay
        if sand < vfs or silt + vfs > 70:
            print('Check texture. Very fine sand must fit within sand and silt + VFS must be ≤ 70%.')
            return
        parts = equation(silt, clay, vfs, om, structure, permeability)
        k = sum(parts)
        if k <= 0:
            print('Non-positive K. Reconsider these classes and the applicability of the equation.')
            return
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.8), layout='constrained')
        a.barh(['Texture + OM', 'Structure', 'Permeability'], parts, color=['#976332','#2b7974','#426896'])
        a.axvline(0, color='.25', lw=.8)
        a.set_title('Signed terms in K')
        a.invert_yaxis()
        b.barh(['Reference', 'Your soil'], [reference, k], color=['#9daeb7','#176c70'])
        b.set_title(f'K = {k:.4f}  ({k/reference-1:+.1%})')
        b.invert_yaxis()
        for ax in (a,b):
            ax.set_xlabel(UNIT)
            ax.spines[['top','right']].set_visible(False)
        plt.show()
        plt.close(fig)
        print(f'Sand {sand:g}% (including {vfs:g}% of whole soil as VFS) | '
              f'Illustrative RUSLE loss {700*k*2*.15:.2f} t/ha/yr')

    reset = w.Button(description='Restore reference')
    def restore(_):
        for name, widget in controls.items():
            widget.value = initial[name]
    reset.on_click(restore)
    out = w.interactive_output(show, controls)
    display(w.VBox([w.HBox([controls[a], controls[b]]) for a,b in
                    [('silt','clay'),('vfs','om'),('structure','permeability')]] + [reset,out]))
    return controls


def compare_samples(table, audit):
    ids = list(table.ID)
    left = w.Dropdown(description='A', options=ids, value=ids[0])
    right = w.Dropdown(description='B', options=ids, value=ids[1])
    excluded = audit.loc[audit.status != 'Ready']
    points = table.set_index('ID')

    def show(a, b):
        if a == b:
            print('Select two different samples.')
            return
        pair = points.loc[[a,b]]
        fig, (ax, bars) = plt.subplots(1, 2, figsize=(10, 3.9), layout='constrained')
        if len(excluded):
            ax.scatter(excluded.X, excluded.Y, marker='x', color='.6', label='Excluded')
            ax.legend(loc='best')
        dots = ax.scatter(table.X, table.Y, c=table.K, s=48, cmap='viridis')
        for label, (_, row) in zip('AB', pair.iterrows()):
            ax.scatter(row.X, row.Y, s=140, facecolors='none', edgecolors='black')
            ax.annotate(label, (row.X,row.Y), xytext=(8,5), textcoords='offset points', weight='bold')
        ax.set_aspect('equal')
        ax.set(xlabel='Easting (m)', ylabel='Northing (m)', title='Sample locations')
        ax.ticklabel_format(useOffset=False, style='plain')
        ax.tick_params(labelsize=8)
        fig.colorbar(dots, ax=ax, orientation='horizontal', label='K', shrink=.8)
        x = np.arange(4)
        for offset, label, (key, row), colour in zip([-.18,.18], 'AB', pair.iterrows(), ['#176c70','#ad5d27']):
            bars.bar(x+offset, row[['texture_OM','structure','permeability','K']].astype(float),
                     width=.36, color=colour, label=f'{label} · {key}')
        bars.set_xticks(x, ['Texture\n+ OM','Structure','Permeability','Total K'], fontsize=9)
        bars.set(ylabel=UNIT, title='What explains the difference?')
        bars.legend()
        bars.set_ylim(top=pair.K.max()*1.35)
        plt.show()
        plt.close(fig)
        display(pair[['silt','clay','sand','OC','OM','VFS','S','Pclass','K']].round(5))
        print(f'At fixed R, LS, C and P, predicted loss at B differs by {pair.K.iloc[1]/pair.K.iloc[0]-1:+.1%} from A.')
    out = w.interactive_output(show, dict(a=left,b=right))
    display(w.HBox([left,right]),out)
    return left,right


def epic_k(sand, silt, clay, oc):
    """EPIC erodibility in SI units. All inputs are percentages by mass."""
    sand, silt, clay, oc = np.broadcast_arrays(*[
        np.asarray(v, dtype=float) for v in (sand, silt, clay, oc)])
    if (any(not np.isfinite(v).all() or (v < 0).any() or (v > 100).any()
            for v in (sand, silt, clay, oc)) or np.any(silt + clay == 0)
            or np.any(abs(sand + silt + clay - 100) > 1)):
        raise ValueError('Check texture percentages and organic carbon before using EPIC.')
    sn = 1 - sand / 100
    coarse = .2 + .3 * np.exp(-.0256 * sand * (1 - silt / 100))
    fines = (silt / (clay + silt))**.3
    carbon = 1 - .25 * oc / (oc + np.exp(3.72 - 2.95 * oc))
    sandy = 1 - .7 * sn / (sn + np.exp(-5.51 + 22.9 * sn))
    return .1317 * coarse * fines * carbon * sandy


def ranking_lab(table):
    """Compare equal-size sample lists. Keep original row order for ties."""
    size = w.IntSlider(description='Visits', min=1, max=len(table),
                       value=min(5, len(table)), continuous_update=False)
    def show(n):
        codes = np.zeros(len(table), dtype=int)
        for value, key in [(1, 'K'), (2, 'K_EPIC')]:
            codes[np.argsort(-table[key].to_numpy(), kind='stable')[:n]] += value
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3), layout='constrained')
        limit = 1.08 * table[['K', 'K_EPIC']].max().max()
        a.plot([0, limit], [0, limit], '--', color='#788389', lw=1)
        for code, (label, color) in enumerate([('Neither', '#bac6c7'), ('Nomograph only', '#116b74'),
                                               ('EPIC only', '#b65020'), ('Both', '#583471')]):
            rows = table.loc[codes == code]
            a.scatter(rows.K, rows.K_EPIC, color=color, label=label)
            b.scatter(rows.X, rows.Y, color=color)
        for row in table.loc[(codes == 1) | (codes == 2)].itertuples():
            b.annotate(str(row.ID), (row.X, row.Y), xytext=(4, 3), textcoords='offset points', fontsize=8)
        a.set(xlim=(0, limit), ylim=(0, limit), xlabel='Nomograph K (SI)', ylabel='EPIC K (SI)',
              title='Above the line: higher K with EPIC')
        a.set_aspect('equal')
        a.legend(fontsize=8, loc='upper left')
        b.set(xlabel='Easting (m)', ylabel='Northing (m)', title='Which visits change?')
        b.set_aspect('equal')
        b.ticklabel_format(useOffset=False, style='plain')
        b.tick_params(labelsize=8)
        b.margins(.13)
        plt.show()
        plt.close(fig)
        common = (codes == 3).sum()
        print(f'Shared visits: {common}/{n} ({common/n:.1%}) | Replace {n-common} visits')
        for code, name in [(1, 'Nomograph only'), (2, 'EPIC only')]:
            print(name, list(table.loc[codes == code, 'ID']))
    display(size, w.interactive_output(show, dict(n=size)))
    return size


def export_samples(root, site, table, audit):
    choice = w.Dropdown(description='Export K', options=['Nomograph', 'EPIC']
                        if 'K_EPIC' in table else ['Nomograph'])
    button = w.Button(description='Save K samples', icon='save')
    out = w.Output()

    @out.capture(clear_output=True)
    def save(_):
        model = choice.value
        folder = Path(root) / 'iMPACT-Start' / 'results' / (site + pd.Timestamp.now().strftime(f'_K_{model}_%Y%m%d_%H%M%S_%f'))
        saved = table.assign(K_nomograph=table.K, equation=model)
        if model == 'EPIC':
            saved['K'] = table.K_EPIC
        folder.mkdir(parents=True)
        points = saved[['ID','X','Y','K']].rename(columns={'K':'Z'})
        points.to_excel(folder/'K_factor.xlsx', index=False)
        saved.to_csv(folder/'calculation.csv', index=False)
        audit.to_csv(folder/'audit.csv', index=False)
        print('Saved in', folder)
    button.on_click(save)
    display(choice,button,out)
    return button
