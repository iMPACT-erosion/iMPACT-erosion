"""Spatial sampling experiments for iMPACT-Test 3."""
import html
import json
from pathlib import Path
from types import SimpleNamespace

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.spatial.distance import cdist

from .catchment_maps import read_aligned_maps, cell_area_ha, save_maps
from .rusle_viewer import _layer
from .spatial_interpolation import idw


def load_samples(folder, variable):
    layers, grid = read_aligned_maps(folder, {"dem": "topo/dem_catchment.tif"})
    mask = np.isfinite(layers["dem"])
    t = grid["transform"]
    if t.b or t.d or not np.isclose(abs(t.a), abs(t.e)):
        raise ValueError("This exercise uses square, axis-aligned cells.")
    cell_size = np.sqrt(cell_area_ha(grid) * 10000)
    frame = pd.read_excel(folder / "soil" / (variable + ".xlsx"), usecols=["ID", "X", "Y", "Z"])
    frame = frame.dropna().reset_index(drop=True)
    from rasterio.transform import rowcol, xy
    coords = frame[['X','Y']].to_numpy(dtype=float)
    if not np.isfinite(coords).all() or len(np.unique(coords, axis=0)) != len(coords) or len(coords)<4:
        raise ValueError('Provide at least four distinct sample locations.')
    points = np.column_stack(rowcol(t, *coords.T)).astype(int)
    centres = tuple(np.asarray(axis) for axis in xy(t,*np.where(mask),offset='center'))
    if not np.isfinite(frame.Z).all():
        raise ValueError("Check missing or non-finite observations.")
    if (points < 0).any() or (points >= mask.shape).any():
        raise ValueError("Check locations outside the raster extent.")
    outside = (~mask[tuple(points.T)]).sum()
    print(f"{outside} samples outside the valid DEM mask retained as neighbours.")
    return SimpleNamespace(frame=frame, points=points, values=frame.Z.to_numpy(float),
                           mask=mask, grid=grid, cell_size=cell_size, variable=variable,
                           site=folder.name, xi=centres, coords=coords)


def raster(data, values):
    out = np.full(data.mask.shape, np.nan)
    out[data.mask] = values
    return out


def hide_one(data, baseline):
    menu = widgets.Dropdown(description="Hide point", options=list(zip(data.frame.ID.astype(str), range(len(data.points)))))
    power = widgets.FloatSlider(description="Power", min=1, max=4, step=.5, value=2, continuous_update=False)
    reveal = widgets.Checkbox(description="Reveal observation", value=False)

    def update(index, p, show):
        keep = np.arange(len(data.points)) != index
        without = raster(data, idw(data.coords[keep], data.values[keep], data.xi, power=p))
        full = baseline if p == 2 else raster(data, idw(data.coords, data.values, data.xi, power=p))
        row, col = data.points[index]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
        for ax, layer, title in zip(axes, [without, abs(full-without)], ["Estimate without this point", "Absolute change after removal"]):
            if ax is axes[1] and not show:
                ax.text(.5, .5, "Predict the change, then reveal", ha="center", transform=ax.transAxes)
            else:
                low, high = (data.values.min(), data.values.max()) if ax is axes[0] else (0, np.nanmax(layer))
                im = ax.imshow(layer, cmap="YlGnBu" if ax is axes[0] else "YlOrRd", vmin=low, vmax=high)
                fig.colorbar(im, ax=ax, orientation="horizontal", shrink=.8, pad=.04)
                ax.scatter(*data.points[keep, ::-1].T, s=12, color="#183b48")
                ax.scatter(col, row, s=110, facecolors="none", edgecolors="#a91667", linewidths=2)
            ax.set_title(title, fontsize=11)
            ax.set_axis_off()
        plt.show()
        estimate = idw(data.coords[keep], data.values[keep], tuple(data.coords[index, :, None]), p)[0]
        print(f"Predicted {data.variable}: {estimate:.5f}")
        if show:
            print(f"Observed: {data.values[index]:.5f} | Predicted minus observed: "
                  f"{estimate-data.values[index]:+.5f}")

    out = widgets.interactive_output(update, dict(index=menu, p=power, show=reveal))
    display(widgets.VBox([widgets.HBox([menu, power]), reveal, out]))


def ensemble(data, powers, keep_pct, repeats, seed):
    """Cross the same sample subsets with every power. Return valid cells only."""
    n = len(data.points)
    size = max(2, round(n * keep_pct / 100))
    rng = np.random.RandomState(seed)
    subsets = np.array([rng.choice(n, size, replace=False) for _ in range(repeats)])
    if size == n:
        subsets = np.arange(n)[None, :]
    distance = cdist(np.column_stack(data.xi), data.coords)
    weights = [np.maximum(distance, 1e-10) ** (-float(p)) for p in powers]
    draws = np.empty((len(subsets), len(powers), len(distance)))
    for i, subset in enumerate(subsets):
        for j, matrix in enumerate(weights):
            w = matrix[:, subset]
            draws[i, j] = (w * data.values[subset]).sum(axis=1) / w.sum(axis=1)
    return draws, subsets


def explorer(data, layers):
    maps = {}
    digits = 5 if data.variable == "K_factor" else 3
    maximum = max(np.nanmax(layers[k]) for k in ("total_sd", "power_sd", "sample_sd"))
    for name, layer in layers.items():
        low, high, palette = (data.values.min(), data.values.max(), "YlGnBu") if name == "mean" else (0, maximum, "YlOrRd")
        maps[name] = _layer(layer, palette, data.variable, low, high, digits)
    distances = cdist(np.column_stack(data.xi), data.coords)
    cells = {int(idx): [*[float(a.flat[idx]) for a in layers.values()],
                        float(distances[i].min())]
             for i, idx in enumerate(np.flatnonzero(data.mask))}
    payload = dict(maps=maps, cells=cells, points=data.points.tolist(), digits=digits,
                   w=data.mask.shape[1], h=data.mask.shape[0])
    page = Path(__file__).with_name("interpolation_map.html").read_text(encoding="utf-8")
    page = page.replace("__DATA__", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    display({"text/html": '<iframe title="IDW uncertainty" sandbox="allow-scripts" '
             'style="width:100%;height:490px;border:0" srcdoc="' + html.escape(page, quote=True) + '"></iframe>'}, raw=True)


def experiment(data, summarise):
    mode = widgets.Dropdown(description="Vary", options=["Both", "Power only", "Samples only"])
    keep = widgets.IntSlider(description="Keep (%)", min=40, max=100, step=5, value=75)
    span = widgets.FloatRangeSlider(description="Powers", min=1, max=4, step=.5, value=(1,3))
    repeats = widgets.Dropdown(description="Subsets", options=[10, 30, 60], value=30)
    seed = widgets.IntSlider(description="Seed", min=0, max=100, value=42)
    button = widgets.Button(description="Run experiment", button_style="success")
    output = widgets.Output()
    result = {}

    @output.capture(clear_output=True, wait=True)
    def run(_):
        button.disabled = True
        try:
            powers = [2.] if mode.value == "Samples only" else list(np.arange(span.value[0], span.value[1]+.01, .5))
            pct = 100 if mode.value == "Power only" else keep.value
            draws, subsets = ensemble(data, powers, pct, repeats.value, seed.value)
            layers = {key: raster(data, values) for key, values in summarise(draws).items()}
            settings = dict(site=data.site, variable=data.variable, mode=mode.value,
                            powers=str(powers), retained=len(subsets[0]), subsets=len(subsets), seed=seed.value)
            print(f"{data.site} · {data.variable} | {len(subsets[0])}/{len(data.points)} points per subset "
                  f"| {len(subsets)} subsets × {len(powers)} powers | Seed {seed.value}")
            print("Powers:", ", ".join(f"{p:g}" for p in powers))
            print(f"Mean cell SD: {np.nanmean(layers['total_sd']):.6f} | Maximum: {np.nanmax(layers['total_sd']):.6f}")
            explorer(data, layers)
            result.update(layers=layers, settings=settings, subsets=subsets)
        finally:
            button.disabled = False

    button.on_click(run)
    display(widgets.VBox([mode, widgets.HBox([keep, span]), widgets.HBox([repeats, seed]), button, output]))
    run(None)
    return result


def export(destination, data, result, errors):
    save_maps(destination, data.grid, result["layers"], result["settings"], units=data.variable)
    errors.to_csv(destination / "leave_one_out.csv", index=False)
    pd.DataFrame(data.frame.ID.to_numpy()[result["subsets"]]).to_csv(destination / "sample_ids.csv", index=False)
