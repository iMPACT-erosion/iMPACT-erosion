"""Paired steepness experiments for Start 8 and 10."""
import ipywidgets as w
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from IPython.display import display

from .catchment_maps import read_aligned_maps
from .dem_analysis import ls_factor, slope_terms
from .topography import load_terrain


def quadratic_s(gradient):
    """Wischmeier and Smith (1978) steepness term, gradient in rise/run."""
    gradient = np.asarray(gradient, dtype=float)
    if np.any(gradient < 0):
        raise ValueError('Use non-negative gradients.')
    x = np.sin(np.arctan(gradient))
    return 65.41*x**2 + 4.56*x + .065


def slope_lab(slope, hills, LS, alternative):
    slider = w.FloatSlider(description='Slope (%)', min=0, max=50, value=9,
                           step=.5, continuous_update=False)
    def update(grade):
        g = np.linspace(0, 50, 501)
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
        for fn, name, color in [(lambda s: slope_terms(s)[0], 'Piecewise', '#176675'),
                                (quadratic_s, 'Quadratic', '#b74b20')]:
            a.plot(g, fn(g/100), color=color, label=f'{name} · S = {fn(grade/100):.3f}')
            a.scatter(grade, fn(grade/100), color=color)
        a.set(xlabel='Gradient (%)', ylabel='Steepness factor S', title='Same gradient, two responses')
        a.legend()
        delta = np.where(hills, alternative - LS, np.nan)
        limit = max(.01, np.nanpercentile(abs(delta), 98))
        im = b.imshow(delta, cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='nearest')
        b.set_title('Quadratic LS − piecewise LS')
        b.set_axis_off()
        fig.colorbar(im, ax=b, extend='both', label='Difference in LS')
        plt.show()
        plt.close(fig)
        print(f'Hillslopes steeper than {grade:g}%: {np.mean(slope[hills]*100 > grade):.1%}')
        print(f'Mean LS · piecewise {LS[hills].mean():.3f} | quadratic {alternative[hills].mean():.3f}')
    display(slider, w.interactive_output(update, dict(grade=slider)))
    return slider


def paired_ls(root, run, path):
    """Reuse a Start 8 pair or rebuild both layers together, never mix sources."""
    folder = root / 'Case_studies' / run.site
    if path and path.with_name('LS_quadratic.tif').exists():
        layers, _ = read_aligned_maps(folder, dict(dem='topo/dem_catchment.tif',
                                      alt=path.with_name('LS_quadratic.tif').resolve()))
        print('Paired Start 8 maps ·', path.parent.name)
        return run.maps.LS, layers['alt']
    terrain = load_terrain(folder)
    length, _, base = ls_factor(terrain.slope, terrain.counts['Dinf'], terrain.dx)
    print('No saved pair selected · rebuilding both Start 8 maps with Dinf for this experiment.')
    return (np.where(terrain.hills, base, np.nan),
            np.where(terrain.hills, length * quadratic_s(terrain.slope), np.nan))


def priority_comparison(first, second, percent):
    """Evaluate the same fixed-area plans under both structures on common cells."""
    pair = np.stack([first, second])
    mask = (np.isfinite(pair) & (pair >= 0)).all(axis=0)
    if not mask.any() or not 0 < percent <= 100:
        raise ValueError('Use overlapping loss maps and a share in (0, 100].')
    rates = pair[:, mask]
    n = max(1, round(mask.sum()*percent/100))
    ranks = np.argsort(-rates, axis=1, kind='stable')[:, :n]
    codes = np.zeros(mask.sum(), dtype=int)
    codes[ranks[0]] += 1
    codes[ranks[1]] += 2
    locations = np.full(mask.shape, np.nan)
    locations[mask] = codes
    # Rows are evaluating models, columns are alternative treatment footprints.
    avoided = .5 * rates[:, ranks].sum(axis=2)
    return locations, n, rates.sum(axis=1), avoided


def priority_lab(first, second, ha):
    slider = w.IntSlider(description='Area (%)', min=1, max=100, value=20, continuous_update=False)
    def update(percent):
        zones, n, totals, saved = priority_comparison(first, second, percent)
        common = np.sum(zones == 3)
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
        colors = ['#e1e6e8', '#176675', '#c65216', '#42245d']
        im = a.imshow(zones, cmap=ListedColormap(colors), vmin=-.5, vmax=3.5, interpolation='nearest')
        a.set_title(f'Same priority cells · {common/n:.1%}')
        a.set_axis_off()
        fig.colorbar(im, ax=a, orientation='horizontal', ticks=range(4)).ax.set_xticklabels(
            ['Neither', 'Piecewise', 'Quadratic', 'Both'])
        for i, label in enumerate(['Piecewise plan', 'Quadratic plan']):
            b.bar(np.arange(2)+(i-.5)*.36, saved[:, i]*ha, width=.36, color=colors[i+1], label=label)
        b.set(xticks=[0, 1], xticklabels=['Piecewise S', 'Quadratic S'],
              ylabel='Avoided loss (t/yr)', title='Evaluate both plans with each equation')
        b.legend(loc='upper left', bbox_to_anchor=(0, -.08), ncol=2, fontsize=9)
        plt.show()
        plt.close(fig)
        print(f'Compared {np.isfinite(zones).sum()*ha:.3f} ha | Treat {n*ha:.3f} ha | Relocate {(n-common)*ha:.3f} ha | Overlap {common/n:.1%}')
        for i, name in enumerate(['Piecewise', 'Quadratic']):
            gap = saved[i, i] - saved[i, 1-i]
            print(f'{name} · baseline {totals[i]*ha:.2f} t/yr | Avoided loss forgone with the other plan: {max(0,gap)*ha:.3f} t/yr')
    display(slider, w.interactive_output(update, dict(percent=slider)))
    return slider
