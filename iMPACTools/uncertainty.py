"""Sampling, interactive comparisons and exports shared by iMPACT-Test."""

import json
import html
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from IPython.display import display

from .rusle_viewer import _layer

labels = ['R', 'K', 'LS', 'C', 'P']
names = ['R', 'K_scale', 'LS_scale', 'C', 'P']


def draw_inputs(n, distribution, seed, ranges, centre):
    # Reuse the same random probabilities when comparing different assumptions.
    u = np.random.RandomState(seed).random_sample((n, 5))
    samples = {}
    for j, (name, mode, (lo, hi)) in enumerate(zip(names, centre, ranges)):
        if lo == hi:
            values = np.full(n, lo)
        elif distribution == 'Uniform':
            values = lo + (hi - lo) * u[:, j]
        else:
            # Convert uniform probabilities to triangular draws on [lo, hi].
            p = u[:, j]
            width = hi - lo
            values = np.where(p < (mode - lo) / width,
                              lo + np.sqrt(p * width * (mode - lo)),
                              hi - np.sqrt((1 - p) * width * (hi - mode)))
        samples[name] = values
    return pd.DataFrame(samples)


def probability_map(reference, ratios, threshold):
    valid = np.isfinite(reference)
    # Count draws strictly above the threshold at each cell, using sorted ratios.
    ordered = np.sort(ratios)
    result = np.full(reference.shape, np.nan)
    result[valid] = 0
    positive = valid & (reference > 0)
    cutoff = threshold / reference[positive]
    below_or_equal = np.searchsorted(ordered, cutoff, side='right')
    result[positive] = 100 * (len(ordered) - below_or_equal) / len(ordered)
    return result

def get_ranges(widths, centre):
    return [(v * (1 - w/100), v * (1 + w/100) if name != 'P' else v)
            for name, v, w in zip(names, centre, widths)]


def risk_viewer(reference, risk, ratios, threshold):
    # The browser only needs the reference map and the sorted ratios.
    layer = _layer(risk, 'YlOrRd', 'Exceedance (%)', 0, 100, 0)
    payload = dict(layer=layer, width=risk.shape[1], height=risk.shape[0],
                   cells={int(i): [reference.flat[i], risk.flat[i]] for i in np.flatnonzero(np.isfinite(risk))},
                   threshold=threshold, ratios=np.sort(ratios).tolist(),
                   average=float(100*np.mean(np.nanmean(reference)*ratios > threshold)))
    template = Path(__file__).with_name('risk_map.html').read_text(encoding='utf-8')
    page = template.replace('__DATA__', json.dumps(payload, allow_nan=False, separators=(',', ':')))
    frame = '<iframe title="Local exceedance" sandbox="allow-scripts" style="border:0;width:100%;height:445px" srcdoc="' + html.escape(page, quote=True) + '"></iframe>'
    display({'text/html': frame}, raw=True)


def show_uncertainty(site, y, threshold, original):
    low, middle, high = np.percentile(y, [5, 50, 95])
    width0 = np.diff(np.percentile(original, [5, 95]))[0]
    fig, hist = plt.subplots(figsize=(9, 3), constrained_layout=True)
    edges = np.histogram_bin_edges(np.r_[y, original], bins=40)
    hist.hist(y, bins=edges, color='#19776e', edgecolor='white', linewidth=.4, label='Current')
    hist.hist(original, bins=edges, histtype='step', color='#203754', lw=1.6, label='Initial ranges')
    hist.axvspan(low, high, color='goldenrod', alpha=.18, label='Middle 90%')
    hist.axvline(threshold, color='#ac3925', ls='--', label='Threshold')
    hist.set(title=f'{site} · Modelled area', xlabel='Mean soil loss (t/ha/yr)', ylabel='Draws')
    hist.legend(fontsize=8)
    plt.show()
    print(f'Median: {middle:.2f} | Middle 90%: {low:.2f} to {high:.2f} t/ha/yr')
    print(f'Probability that the area mean exceeds {threshold:g} t/ha/yr: {(y > threshold).mean():.1%}')
    print(f'Interval width: {high-low:.2f} | Half-width target: {width0/2:.2f} t/ha/yr',
          '— Target reached!' if high-low <= width0/2 else '— Try narrowing another range.')


def slider(label, value, maximum, step=5):
    return widgets.IntSlider(description=label, value=value, min=0, max=maximum,
                             step=step, continuous_update=False)

def monte_carlo_lab(experiment, threshold0):
    controls = {
        'n': widgets.Dropdown(description='Draws', options=[100, 500, 1000, 5000, 10000, 50000], value=5000),
        'distribution': widgets.ToggleButtons(options=['Uniform', 'Triangular']),
        'seed': slider('Seed', 42, 100, 1),
        'threshold': slider('Threshold', threshold0, 200, 1)
    }
    for key, label, width in zip(names, ['R ±%', 'K ±%', 'LS ±%', 'C ±%', 'P −%'], [20, 15, 10, 50, 20]):
        controls[key] = slider(label, width, 80)

    reset = widgets.Button(description='Reset ranges')
    c_only = widgets.Button(description='Only C varies')
    def set_widths(values):
        for key, value in zip(names, values):
            controls[key].value = value
    reset.on_click(lambda _: set_widths([20, 15, 10, 50, 20]))
    c_only.on_click(lambda _: set_widths([0, 0, 0, 50, 0]))
    panel = widgets.interactive_output(experiment, controls)
    display(widgets.VBox([controls['distribution'],
                          widgets.HBox([controls['n'], controls['seed']]),
                          widgets.HBox([controls['R'], controls['K_scale']]),
                          widgets.HBox([controls['LS_scale'], controls['C']]),
                          widgets.HBox([controls['P'], controls['threshold']]), widgets.HBox([reset, c_only]), panel]))
    return controls


def ecdf(values, grid):
    return np.searchsorted(np.sort(values), grid, side='right') / len(values)

def inspect_groups(groups, Y, initial='C'):
    bins = len(groups[0])
    def show_gap(factor, group):
        subset = groups[labels.index(factor)][group - 1]
        grid_y = np.sort(Y)
        full, part = ecdf(Y, grid_y), ecdf(subset, grid_y)
        i = np.argmax(abs(full - part))
        gap = abs(full[i] - part[i])
        fig, ax = plt.subplots(figsize=(8, 3.7), constrained_layout=True)
        ax.step(grid_y, full, where='post', color='#34495e', label='All draws')
        ax.step(grid_y, part, where='post', color='teal', label=f'{factor} · group {group} of {bins}')
        ax.plot([grid_y[i]] * 2, [full[i], part[i]], 'o-', color='#ce5b28', label=f'KS = {gap:.3f}')
        ax.set(xlabel='Mean soil loss (t/ha/yr)', ylabel='Cumulative probability', ylim=(-.03, 1.03))
        ax.legend()
        plt.show()
        print(f'Group median: {np.median(subset):.2f} | All draws: {np.median(Y):.2f} t/ha/yr')
        print(f'Largest gap at {grid_y[i]:.2f} t/ha/yr: {100*gap:.1f} percentage points.')

    factor = widgets.ToggleButtons(options=labels, value=initial, description='Factor')
    group = widgets.IntSlider(min=1, max=bins, value=1, description='Group', continuous_update=False)
    curves = widgets.interactive_output(show_gap, dict(factor=factor, group=group))
    display(widgets.VBox([factor, group, curves]))


def plot_scores(sample, scores, baseline, site):
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    order = scores.loc[labels].sort_values('PAWN').index
    table = scores.loc[order]
    dummy = scores.loc['Dummy']
    ax.axvspan(dummy.p05, dummy.p95, color='#e5e7eb', label='Dummy 5–95%')
    ax.axvline(dummy.PAWN, ls=':', color='grey')
    ax.barh(order, table.PAWN, height=.54, color='teal',
            xerr=[table.PAWN-table.p05, table.p95-table.PAWN], capsize=3)
    ax.scatter(baseline.loc[order, 'PAWN'], order, marker='D', color='#ce5b28',
               zorder=4, label='Initial score')
    ax.set(xlabel='PAWN (median KS)', title='Which input matters most?', xlim=(0, 1))
    ax.legend(loc='lower right', fontsize=8)
    y = sample.mean_t_ha_yr
    lo, hi = np.percentile(y, [5, 95])
    hist.hist(y, bins=32, color='#19776e', edgecolor='white', linewidth=.4)
    hist.axvspan(lo, hi, color='goldenrod', alpha=.18, label='Middle 90%')
    hist.set(xlabel='Mean soil loss (t/ha/yr)', ylabel='Draws', title=f'{site} · Predicted losses')
    hist.legend(fontsize=8)
    plt.show()
    print(f'Middle 90%: {lo:.2f} to {hi:.2f} t/ha/yr | Width: {hi-lo:.2f} t/ha/yr')
    print('   '.join(f'{key}: {scores.loc[key, "PAWN"]:.3f}' for key in list(order[::-1]) + ['Dummy']))


def pawn_lab(analyse, baseline, site):
    from safepython import PAWN
    widths = [widgets.IntSlider(description=label + (' −%' if label == 'P' else ' ±%'),
                                min=5, max=80, step=5, value=w)
              for label, w in zip(labels, [20, 15, 10, 50, 20])]
    n = widgets.Dropdown(description='Draws', options=[500, 1000, 2000, 5000, 10000], value=5000)
    bins = widgets.Dropdown(description='Groups', options=[5, 10, 20], value=10)
    seed = widgets.IntSlider(description='Seed', min=0, max=100, value=42)
    shape = widgets.ToggleButtons(options=['Uniform', 'Triangular'])
    button = widgets.Button(description='Run analysis', icon='play', button_style='success')
    output = widgets.Output()
    result = {}

    @output.capture(clear_output=True, wait=True)
    def update(_):
        settings = dict(n=n.value, distribution=shape.value, seed=seed.value,
                        bins=bins.value, widths=[w.value for w in widths])
        button.disabled = True
        try:
            sample, scores = analyse(**settings)
            print(f'{site} | {n.value} draws | {bins.value} groups | {shape.value} | Seed {seed.value}')
            print('   '.join(f'{k}: {v}%' for k, v in zip(labels, settings['widths'])))
            plot_scores(sample, scores, baseline, site)
            leader = scores.loc[labels, 'PAWN'].idxmax()
            print(f'Highest score: {leader}. Explore the groups for this run below.')
            groups = PAWN.pawn_split_sample(sample[names].to_numpy(),
                                            sample.mean_t_ha_yr.to_numpy(), bins.value)[0]
            inspect_groups(groups, sample.mean_t_ha_yr.to_numpy(), leader)
            result.update(settings=settings, sample=sample, scores=scores)
        finally:
            button.disabled = False

    def preset(title, values):
        control = widgets.Button(description=title)
        def apply(_):
            for slider, value in zip(widths, values):
                slider.value = value
            update(None)
        control.on_click(apply)
        return control

    presets = widgets.HBox([preset('Initial ranges', [20, 15, 10, 50, 20]),
                            preset('Narrow C', [20, 15, 10, 5, 20]),
                            preset('Equal ±20%*', [20, 20, 20, 20, 20])])
    button.on_click(update)
    display(widgets.VBox([shape, widgets.HBox([n, bins]), widgets.HBox(widths[:2]),
                          widgets.HBox(widths[2:4]), widgets.HBox([widths[4], seed]),
                          presets, button, output]))
    update(None)
    return result


def plot_stability(stability, sizes):
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for label in labels + ['Dummy']:
        by_size = stability.groupby('draws')[label]
        line, = ax.plot(sizes, by_size.median(), 'o--' if label == 'Dummy' else 'o-', label=label)
        ax.fill_between(sizes, by_size.min().to_numpy(), by_size.max().to_numpy(),
                        color=line.get_color(), alpha=.12)
    ax.set(xlabel='Model runs', ylabel='PAWN score', xticks=sizes, ylim=(0, None))
    ax.legend(ncol=3, fontsize=9)
    plt.show()


def save_mc(destination, controls, simulate, centre, site, maps, reference):
    grid, area, mean0 = maps.grid, maps.area, np.nanmean(reference)
    choices = {key: control.value for key, control in controls.items()}
    ranges = get_ranges([choices.pop(key) for key in names], centre)
    threshold = choices.pop('threshold')
    runs = simulate(ranges=ranges, **choices)
    runs['above_threshold'] = runs.mean_t_ha_yr > threshold
    risk = probability_map(reference, runs.ratio.values, threshold)
    destination.mkdir(parents=True, exist_ok=False)
    runs.to_csv(destination / 'draws.csv', index=False)
    settings = dict(choices, site=site, threshold_t_ha_yr=threshold,
                    reference_t_ha_yr=mean0, area_ha=area)
    for name, (lo, hi), mode in zip(names, ranges, centre):
        settings[name + '_min'] = lo
        settings[name + '_reference'] = mode
        settings[name + '_max'] = hi
    pd.DataFrame([settings]).to_csv(destination / 'settings.csv', index=False)
    profile = grid.copy()
    profile.update(driver='GTiff', dtype='float32', count=1, nodata=-9999.)
    with rasterio.open(destination / 'exceedance_pct.tif', 'w', **profile) as dst:
        dst.write(np.where(maps.valid, risk, -9999).astype('float32'), 1)
        dst.update_tags(units='percent', threshold_t_ha_yr=threshold, case_study=site)

def save_pawn(destination, result, site, mean0, area, centre):
    R0, _, _, C0, P0 = centre
    destination.mkdir(parents=True, exist_ok=False)
    result['sample'].to_csv(destination / 'draws.csv', index=False)
    result['scores'].to_csv(destination / 'pawn.csv', index_label='factor')
    settings = result['settings'].copy()
    for label, width in zip(labels, settings.pop('widths')):
        settings[label + '_departure_pct'] = width
    settings.update(site=site, mean_reference=mean0, area_ha=area, resamples=100,
                    R0=R0, C0=C0, P0=P0, K_method='IDW')
    pd.DataFrame([settings]).to_csv(destination / 'settings.csv', index=False)
