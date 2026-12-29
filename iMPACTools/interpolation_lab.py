"""Input, comparison and export helpers for iMPACT-Test 2."""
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
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist

from .catchment_maps import read_aligned_maps, cell_area_ha, save_maps
from .rusle_viewer import _layer
from . import spatial_interpolation as methods

MODELS = {"Spherical": methods.spherical_variogram, "Exponential": methods.exponential_variogram,
          "Gaussian": methods.gaussian_variogram}
NAMES = ["Nearest", "Linear", "Cubic", "IDW", "Kriging"]
FIELD = "Measured Z"
DEMO = "Practice with elevation"


def choose_file(root, site):
    folder = root / "Case_studies" / site
    paths = sorted(p for p in folder.glob("*/*.xls*")
                   if p.suffix.lower() in (".xlsx", ".xls") and not p.name.startswith("~$")
                   and p.parent.name != "climate")
    plans = sorted((root / "iMPACT-Test" / "results").glob(site + "_Sampling_*/measurements.xlsx"),
                   reverse=True)
    estimates = sorted((root / "iMPACT-Start" / "results").glob(site + "_K_*/K_factor.xlsx"),
                       reverse=True)
    options = [(str(p.relative_to(root)), p) for p in plans + estimates + paths]
    default = folder / "soil" / "K_factor.xlsx"
    book = widgets.Dropdown(description="File", options=options, value=default,
                            layout=widgets.Layout(width="95%"))
    sheet = widgets.Dropdown(description="Sheet")
    mode = widgets.ToggleButtons(options=[FIELD, DEMO])
    note = widgets.HTML()
    def update(_=None):
        try:
            with pd.ExcelFile(book.value) as excel:
                sheet.options = excel.sheet_names
                sheet.index = 0
            note.value = "Use elevation only for a practice run." if book.value in plans else ""
        except (ValueError, ImportError, OSError) as exc:
            sheet.options = []
            note.value = html.escape(str(exc))
    book.observe(update, names="value")
    update()
    display(widgets.VBox([book, sheet, mode, note]))
    return book, sheet, mode


def load(folder, path, sheet, mode):
    layers, grid = read_aligned_maps(folder, {"dem": "topo/dem_catchment.tif"})
    cell_area_ha(grid)
    dem = layers["dem"]
    valid = np.isfinite(dem)
    if not sheet:
        raise ValueError("Select an available worksheet.")
    frame = pd.read_excel(path, sheet_name=sheet)
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    needed = ["X", "Y"] + (["Z"] if mode == FIELD else [])
    if not set(needed).issubset(frame):
        raise ValueError("Choose a point table with X, Y and measured Z, or X and Y in practice mode.")
    if "ID" not in frame:
        frame["ID"] = np.arange(1, len(frame)+1)
    count = len(frame)
    for col in needed:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.loc[np.isfinite(frame[needed]).all(axis=1), ["ID"] + needed].copy()
    if frame.empty:
        raise ValueError("No complete rows. Fill Z or choose Practice with elevation for an empty field sheet.")
    frame["row"], frame["col"] = rowcol(grid["transform"], frame.X, frame.Y)
    if not (frame.row.between(0, dem.shape[0]-1) & frame.col.between(0, dem.shape[1]-1)).all():
        raise ValueError("Some coordinates fall outside the raster. Check site, CRS and X/Y order.")
    rc = (frame.row.to_numpy(), frame.col.to_numpy())
    frame["inside"] = valid[rc]
    if mode == DEMO:
        frame["Z"] = dem[rc]
        frame = frame.loc[frame.inside].copy()
    if frame.duplicated(["X", "Y"]).any():
        raise ValueError("Repeated X/Y locations. Review or aggregate replicates before interpolation.")
    points = frame[["X", "Y"]].to_numpy(float)
    if len(frame) < 4 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("Choose at least four distinct sites spanning a two-dimensional area.")
    centres = tuple(np.asarray(v) for v in xy(grid["transform"], *np.where(valid), offset="center"))
    hull = Delaunay(points).find_simplex(np.column_stack(centres)) >= 0
    print(f"{folder.name} · {path.name} · {sheet} | {mode} | {grid['crs']}")
    print(f"{len(frame)} sites · {count-len(frame)} rows excluded · {(~frame.inside).sum()} outside the catchment mask")
    print(f"{hull.mean():.1%} of valid cell centres inside the sample hull")
    return SimpleNamespace(site=folder.name, path=path, sheet=sheet, mode=mode, frame=frame.reset_index(drop=True),
                           points=points, values=frame.Z.to_numpy(float), valid=valid, grid=grid,
                           dem=dem, xi=centres, hull=hull)


def predict(method, points, values, xi, power, model, scale, bins, plot=False):
    if method == "IDW":
        return methods.idw(points, values, xi, power=power)
    if method == "Kriging":
        return methods.ordinary_kriging(points, values, xi, MODELS[model],
                                        max(np.var(values), 1e-12), scale, bins, plot=plot)[0]
    return griddata(points, values, xi, method=method.lower())


def cross_validate(data, power, model, scale, bins):
    predictions = np.full((len(data.points), len(NAMES)), np.nan)
    for i, point in enumerate(data.points):
        keep = np.arange(len(data.points)) != i
        locations = data.points[keep]
        for j, method in enumerate(NAMES):
            if method in ("Linear", "Cubic") and np.linalg.matrix_rank(locations-locations.mean(0)) < 2:
                continue
            predictions[i, j] = predict(method, locations, data.values[keep], tuple(point[:, None]),
                                         power, model, scale, bins)[0]
    common = np.isfinite(predictions).all(axis=1)
    error = predictions - data.values[:, None]
    table = pd.DataFrame(predictions, columns=NAMES)
    table.insert(0, "ID", data.frame.ID)
    table["Observed"] = data.values
    table["Common"] = common
    summary = pd.DataFrame({"Predicted": np.isfinite(error).sum(axis=0),
                            "Common sites": int(common.sum())}, index=NAMES)
    summary["MAE"] = np.mean(abs(error[common]), axis=0) if common.any() else np.nan
    summary["RMSE"] = np.sqrt(np.mean(error[common]**2, axis=0)) if common.any() else np.nan
    return table, summary


def map_view(data, maps):
    # All maps use a common scale. Raw values are retained in the inspector.
    lo, hi = data.values.min(), data.values.max()
    layers = {name: _layer(layer, "YlGnBu", "Z", lo, hi, 5) for name, layer in maps.items()}
    distance = cdist(np.column_stack(data.xi), data.points).min(axis=1)
    cells = {int(idx): [float(distance[i]), bool(data.hull[i])] +
             [float(z.flat[idx]) if np.isfinite(z.flat[idx]) else None for z in maps.values()]
             for i, idx in enumerate(np.flatnonzero(data.valid))}
    payload = dict(w=data.valid.shape[1], h=data.valid.shape[0], layers=layers, cells=cells,
                   points=data.frame[["col","row"]].values.tolist())
    template = Path(__file__).with_name("interpolation_compare.html").read_text(encoding="utf-8")
    page = template.replace("__DATA__", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    display({"text/html": '<iframe title="Compare interpolated cells" sandbox="allow-scripts" '
             'style="width:100%;height:520px;border:0" srcdoc="' + html.escape(page, quote=True) +
             '"></iframe>'}, raw=True)


def experiment(data):
    power = widgets.FloatSlider(description="IDW power", min=.5, max=10, step=.5, value=2)
    model = widgets.Dropdown(description="Variogram", options=list(MODELS))
    scale = widgets.IntSlider(description="Scale (m)", min=10, max=1000, step=10, value=150)
    bins = widgets.IntSlider(description="Bins", min=5, max=40, value=12)
    button = widgets.Button(description="Compare maps", button_style="success")
    out = widgets.Output()
    result = {}
    @out.capture(clear_output=True, wait=True)
    def run(_):
        button.disabled = True
        try:
            args = (power.value, model.value, scale.value, bins.value)
            maps = {}
            for name in NAMES:
                values = predict(name, data.points, data.values, data.xi, *args, plot=name=="Kriging")
                layer = np.full(data.valid.shape, np.nan)
                layer[data.valid] = values
                maps[name] = layer
            table, summary = cross_validate(data, *args)
            summary["Map coverage (%)"] = [100*np.isfinite(z).sum()/data.valid.sum() for z in maps.values()]
            print(f"{data.mode} | IDW p = {power.value:g} | {model.value} · {scale.value} m · {bins.value} bins")
            map_view(data, maps)
            display(summary.round(6))
            if not table.Common.any():
                print("No common held-out locations. Compare coverage and choose a richer sampling plan.")
            result.update(grid=data.grid, maps=maps, predictions=table, scores=summary,
                          settings=dict(site=data.site, file=data.path.name, sheet=data.sheet, mode=data.mode,
                                        power=power.value, variogram=model.value, scale_m=scale.value,
                                        bins=bins.value, sill=max(np.var(data.values), 1e-12)))
        finally:
            button.disabled = False
    button.on_click(run)
    display(widgets.VBox([widgets.HBox([power, model]), widgets.HBox([scale, bins]), button, out]))
    run(None)
    return result


def hidden_point(data, result):
    menu = widgets.Dropdown(description="Hide ID", options=[(str(v), i) for i,v in enumerate(data.frame.ID)])
    reveal = widgets.Checkbox(description="Reveal Z and errors")
    def update(index, show):
        row = result["predictions"].iloc[index]
        fig, (ax, pred) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
        ax.imshow(data.dem, cmap="Greys", alpha=.35)
        ax.scatter(data.frame.col, data.frame.row, color="#126c65", s=18)
        point = data.frame.iloc[index]
        ax.scatter(point.col, point.row, s=145, ec="#882677", fc="none", lw=2)
        ax.set_axis_off()
        ax.set_title(f"Omitted site · {point.ID}")
        values = row[NAMES].astype(float)
        pred.scatter(values, NAMES, color="#116c65", s=50)
        if show:
            pred.axvline(row.Observed, color="#c65c21", ls="--", label="Observed")
            pred.legend()
        pred.set_xlabel("Predicted Z")
        plt.show()
        report = pd.DataFrame({"Prediction": values})
        if show:
            report["Error"] = values - row.Observed
            print(f"Observed Z = {row.Observed:.6g}")
        display(report.round(6))
    output = widgets.interactive_output(update, dict(index=menu, show=reveal))
    display(widgets.VBox([widgets.HBox([menu, reveal]), output]))
    return menu


def save_run(destination, result):
    labels = {"Nearest":"nearest", "Linear":"linear", "Cubic":"cubic", "IDW":"IDW", "Kriging":"ordinary kriging"}
    settings = result["settings"]
    name = "Practice_elevation" if settings["mode"] == DEMO else Path(settings["file"]).stem
    layers = {f"{name}_interpolated_map({labels[k]})": z for k,z in result["maps"].items()}
    save_maps(destination, result["grid"], layers, settings, "m" if settings["mode"] == DEMO else "source Z units")
    result["predictions"].to_csv(destination / "held_out.csv", index=False)
    result["scores"].to_csv(destination / "scores.csv", index_label="method")
