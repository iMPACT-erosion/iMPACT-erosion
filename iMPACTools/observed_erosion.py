"""Spatial comparisons for iMPACT-Test 4. Keep field and raster support separate."""
import html
import json
from pathlib import Path
from types import SimpleNamespace

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from rasterio.transform import rowcol, xy
from scipy.interpolate import griddata
from scipy.spatial.distance import cdist

from .catchment_maps import read_aligned_maps, cell_area_ha
from .spatial_interpolation import idw
from .rusle_viewer import _layer

FILES = {"DEM": "topo/dem_catchment.tif", "Slope (%)": "topo/slope.tif",
         "D8 accumulation (cells)": "flow/flow_acc_D8.tif", "LS": "topo/LS_factor.tif",
         "Profile curvature": "topo/curvature_profile.tif",
         "Plan curvature": "topo/curvature_plan.tif",
         "K (IDW)": "soil/K_factor_interpolated_map(IDW).tif"}
FEATURES = list(FILES)[1:]
SHEETS = {"Pu": ("SL_Pu", "1"), "Cs": ("SL_Cs", "1"),
          "Tree mounds": ("SL_TreeMounds", "biological")}


def load_site(folder):
    folder = Path(folder)
    layers, grid = read_aligned_maps(folder, FILES)
    cell_area_ha(grid)
    layers["Slope (%)"] *= 100
    inside = np.isfinite(layers.pop("DEM"))
    tables = {}
    for key, (name, sheet) in SHEETS.items():
        path = folder / "soil_loss" / (name + ".xlsx")
        if not path.exists():
            continue
        frame = pd.read_excel(path, sheet_name=sheet, usecols=["ID", "X", "Y", "Z"])
        for col in ["X", "Y", "Z"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame = frame.dropna().copy()
        frame = frame[np.isfinite(frame[["X", "Y", "Z"]]).all(axis=1)].copy()
        frame["row"], frame["col"] = rowcol(grid["transform"], frame.X, frame.Y)
        h, w = inside.shape
        valid = frame.row.between(0, h-1) & frame.col.between(0, w-1)
        frame = frame.loc[valid].copy()
        rc = (frame.row.to_numpy(), frame.col.to_numpy())
        for label, layer in layers.items():
            frame[label] = layer[rc]
        tables[key] = frame.loc[inside[rc]].reset_index(drop=True)
        print(f"{key} · {name}.xlsx ({sheet}) | {len(tables[key])} usable locations inside the DEM")
    return SimpleNamespace(site=folder.name, tables=tables, layers=layers, grid=grid, inside=inside)


def paired(site, source, feature, cutoff=None):
    data = site.tables[source]
    use = np.isfinite(data[feature])
    if cutoff is not None:
        use &= data["D8 accumulation (cells)"] <= cutoff
    return data.loc[use].reset_index(drop=True)


def selectors(site):
    source = widgets.Dropdown(description="Source", options=list(site.tables))
    feature = widgets.Dropdown(description="Feature", options=FEATURES)
    cutoff = widgets.Dropdown(description="D8 limit", options=[("All cells", None), ("≤ 100", 100),
                                                              ("≤ 50", 50), ("≤ 20", 20)])
    display(widgets.VBox([source, feature, cutoff]))
    return source, feature, cutoff


def linked_plot(site, data, feature, correlations):
    layer = np.where(site.inside, site.layers[feature], np.nan)
    lo, hi = np.nanpercentile(layer, [2, 98])
    background = _layer(layer, "YlGnBu", feature, lo, hi, 3)
    records = []
    for i, point in data.iterrows():
        rest = data.drop(i)
        r, rho = correlations(rest[feature], rest.Z)
        records.append([str(point.ID), point.col, point.row, point[feature], point.Z,
                        f"{r:.3f}", f"{rho:.3f}"])
    payload = dict(layer=background, points=records, width=layer.shape[1], height=layer.shape[0],
                   feature=feature)
    template = Path(__file__).with_name("observed_points.html").read_text(encoding="utf-8")
    page = template.replace("__DATA__", json.dumps(payload, allow_nan=False).replace("<", r"\u003c"))
    display({"text/html": '<iframe sandbox="allow-scripts" title="Linked field observations" '
            'style="width:100%;height:485px;border:0" srcdoc="' + html.escape(page, quote=True) +
            '"></iframe>'}, raw=True)


def raster_experiment(site, data, feature, cutoff, correlations):
    terrain = site.layers[feature]
    mask = site.inside & np.isfinite(terrain)
    if cutoff is not None:
        mask &= site.layers["D8 accumulation (cells)"] <= cutoff
    x, y = xy(site.grid["transform"], *np.where(mask), offset="center")
    centres = np.column_stack([x, y])
    points = data[["X", "Y"]].to_numpy()
    values = data.Z.to_numpy()
    if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("Choose a less restrictive filter to include non-collinear sites.")
    linear = griddata(points, values, centres, method="linear")
    common = np.isfinite(linear)
    if common.sum() < 3:
        raise ValueError("Too few cells inside the sample hull. Relax the D8 limit.")
    centres = centres[common]
    rc = tuple(v[common] for v in np.where(mask))
    xmap = terrain[rc]
    nearest = griddata(points, values, centres, method="nearest")
    power = widgets.FloatSlider(description="IDW power", min=1, max=4, step=.5, value=2,
                                continuous_update=False)
    method = widgets.ToggleButtons(options=["IDW", "Linear", "Nearest"])
    result = {}

    def update(selected, p):
        estimates = {"IDW": idw(points, values, tuple(centres.T), p),
                     "Linear": linear[common], "Nearest": nearest}
        rows = [["Field points", len(data), *correlations(data[feature], data.Z)]]
        for name, estimate in estimates.items():
            rows.append([name, len(xmap), *correlations(xmap, estimate)])
        table = pd.DataFrame(rows, columns=["Support", "Count", "Pearson", "Spearman"])
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
        for ax, z, title, cmap in zip(axes[:2], [xmap, estimates[selected]],
                                       [feature, selected + " · Z"], ["YlGnBu", "YlOrRd"]):
            layer = np.full(mask.shape, np.nan)
            layer[rc] = z
            low, high = np.percentile(xmap, [2, 98]) if ax is axes[0] else (values.min(), values.max())
            image = ax.imshow(layer, cmap=cmap, vmin=low, vmax=high)
            ax.scatter(data.col, data.row, s=8, c="#132f40")
            ax.set_title(title, fontsize=11)
            ax.set_axis_off()
            fig.colorbar(image, ax=ax, orientation="horizontal", shrink=.85, pad=.03)
        axes[2].scatter(xmap, estimates[selected], s=3, alpha=.12, color="#116c65")
        axes[2].scatter(data[feature], values, s=22, color="#bd461a", label="Field points")
        axes[2].set(xlabel=feature, ylabel="Z", title="Cells and field points")
        axes[2].legend(fontsize=8)
        plt.show()
        display(table.round(3))
        result.update(table=table, power=p, method=selected)

    out = widgets.interactive_output(update, dict(selected=method, p=power))
    display(widgets.VBox([method, power, out]))
    return result


def neighbours(data, k):
    distance = cdist(data[["X", "Y"]], data[["X", "Y"]])
    np.fill_diagonal(distance, np.inf)
    weights = np.zeros_like(distance)
    indices = np.argsort(distance, axis=1, kind="stable")[:, :k]
    weights[np.arange(len(data))[:, None], indices] = 1 / k
    return weights


def residual_lab(site, data, moran):
    k = widgets.IntSlider(description="Neighbours", min=1, max=min(len(data)-2, 8),
                          value=min(3, len(data)-2), continuous_update=False)
    layer = widgets.ToggleButtons(options=["Z", "Residual"])
    def update(neighbours_count, variable):
        weights = neighbours(data, neighbours_count)
        z = data[variable].to_numpy()
        index = moran(z, weights)
        rng = np.random.RandomState(42)
        shuffled = [moran(rng.permutation(z), weights) for _ in range(299)]
        fig, (ax, hist) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
        ax.imshow(np.where(site.inside, 1., np.nan), cmap="Greys", vmin=0, vmax=6)
        for i, j in zip(*np.where(weights)):
            ax.plot(data.col.iloc[[i,j]], data.row.iloc[[i,j]], lw=.5, color="#8faba5")
        bound = np.max(abs(z))
        options = dict(cmap="RdBu_r", vmin=-bound, vmax=bound) if variable == "Residual" else dict(cmap="YlOrRd")
        dots = ax.scatter(data.col, data.row, c=z, s=46, edgecolors="#263749", zorder=4, **options)
        ax.set_axis_off()
        ax.set_title(variable + " · neighbour links")
        fig.colorbar(dots, ax=ax, orientation="horizontal", shrink=.8, pad=.04)
        hist.hist(shuffled, bins=20, color="#98cfc3", label="Shuffled values")
        hist.axvline(index, color="#b34218", lw=2, label=f"Observed I = {index:.3f}")
        hist.set(xlabel="Moran’s I", ylabel="Shuffles")
        hist.legend(fontsize=8)
        plt.show()
    out = widgets.interactive_output(update, dict(neighbours_count=k, variable=layer))
    display(widgets.VBox([layer, k, out]))
    return k


def save(destination, data, ranking, comparison, settings):
    destination.mkdir(parents=True, exist_ok=False)
    for name, frame in [("points", data), ("features", ranking), ("support", comparison),
                        ("settings", pd.DataFrame([settings]))]:
        frame.to_csv(destination / (name + ".csv"), index=False)
