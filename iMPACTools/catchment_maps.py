"""Shared map loading, plotting and export tools for iMPACT notebooks."""

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from IPython.display import display

RUSLE_FILES = {
    "dem": "topo/dem_catchment.tif",
    "K": "soil/K_factor_interpolated_map(IDW).tif",
    "LS": "topo/LS_factor.tif",
    "hillslope": "flow/stream_mask_D8.tif",
}


def choose_case(folder, required=RUSLE_FILES):
    """Offer only sites containing every requested input."""
    cases = sorted(p.name for p in Path(folder).iterdir()
                   if p.is_dir() and all((p / f).is_file() for f in required.values()))
    if not cases:
        raise FileNotFoundError(f"No complete case study in {folder}. Check {list(required.values())}")
    selector = widgets.Dropdown(options=cases, description="Case study:")
    display(selector)
    return selector


def read_aligned_maps(folder, files):
    """Read named single-band grids on the same pixel grid. Preserve gaps as NaN."""
    layers, grid = {}, None
    for name, filename in files.items():
        with rasterio.open(Path(folder) / filename) as src:
            if grid is None:
                grid = src.meta.copy()
            elif any(src.meta[key] != grid[key] for key in ("crs", "transform", "height", "width")):
                raise ValueError(f"Align {filename} with {next(iter(files.values()))} first.")
            layers[name] = src.read(1, masked=True).astype(float).filled(np.nan)
    return layers, grid


def cell_area_ha(grid):
    """Calculate hectares from the affine transform of a projected metric grid."""
    crs = grid["crs"]
    if not crs or not crs.is_projected or crs.linear_units != "metre":
        raise ValueError("Use a projected grid in metres to calculate area.")
    t = grid["transform"]
    return abs(t.a * t.e - t.b * t.d) / 10000


def load_rusle_maps(folder, ls_path=None, k_path=None):
    """Keep only valid K and LS pairs on mapped D8 hillslopes within the DEM."""
    files = dict(RUSLE_FILES)
    if ls_path is not None:
        files['LS'] = Path(ls_path).resolve()
    samples = k_path is not None and Path(k_path).suffix.lower() == '.xlsx'
    if samples:
        del files['K']
    elif k_path is not None:
        files['K'] = Path(k_path).resolve()
    layers, grid = read_aligned_maps(folder, files)
    cell_ha = cell_area_ha(grid)
    inside = np.isfinite(layers["dem"])
    if samples:
        from . import interpolation_lab as lab
        from .spatial_interpolation import idw
        with pd.ExcelFile(k_path) as book:
            sheet = book.sheet_names[0]
        data = lab.load(Path(folder), Path(k_path), sheet, lab.FIELD)
        if (data.values < 0).any():
            raise ValueError('Check negative K samples before interpolation.')
        layers['K'] = np.full(inside.shape, np.nan)
        layers['K'][inside] = idw(data.points, data.values, data.xi, power=2)
    valid = inside & np.isfinite(layers["hillslope"])
    for key in ("K", "LS"):
        valid &= np.isfinite(layers[key]) & (layers[key] >= 0)
    if not valid.any():
        raise ValueError("No valid hillslope cells overlap. Check the input maps.")
    return SimpleNamespace(K=np.where(valid, layers["K"], np.nan),
                           LS=np.where(valid, layers["LS"], np.nan),
                           valid=valid, grid=grid, cell_ha=cell_ha,
                           area=valid.sum() * cell_ha, catchment=inside.sum() * cell_ha)


def plot_maps(panels):
    """Draw comparable raster panels with individual colour bars."""
    fig, axes = plt.subplots(1, len(panels), figsize=(min(12, 5.5*len(panels)), 4),
                             constrained_layout=True, squeeze=False)
    for ax, (values, title, palette, low, high) in zip(axes.flat, panels):
        image = ax.imshow(values, cmap=palette, vmin=low, vmax=high, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
        fig.colorbar(image, ax=ax, orientation="horizontal", pad=.04, shrink=.85,
                     extend="max" if np.nanmax(values) > high else "neither")
    plt.show()


def scenario_controls(compare, strategies):
    """Connect the cover experiment to the comparison callback."""
    controls = dict(strategy=widgets.ToggleButtons(options=list(strategies), description="Strategy"),
                    budget=widgets.IntSlider(value=20, description="Area (%)", continuous_update=False),
                    effectiveness=widgets.IntSlider(value=50, description="C cut (%)", continuous_update=False))
    output = widgets.interactive_output(compare, controls)
    display(widgets.VBox([*controls.values(), output]))
    return controls


def save_maps(destination, grid, layers, record, units):
    """Write aligned floating-point maps and one row of simulation metadata."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name, layer in layers.items():
        write_layer(destination / (name + ".tif"), grid, layer, record["site"], units)
    pd.DataFrame([record]).to_csv(destination / "summary.csv", index=False)


def write_layer(path, grid, layer, site, units):
    profile = dict(grid, driver="GTiff", dtype="float32", count=1, nodata=-9999.)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.where(np.isfinite(layer), layer, profile["nodata"]).astype("float32"), 1)
        dst.update_tags(units=units, case_study=site)


def export_button(folder, prefix, save_run):
    """Save a fresh run only when the user requests it."""
    button = widgets.Button(description="Save maps and CSV", icon="save")
    message = widgets.Output()

    @message.capture(clear_output=True)
    def export(_):
        destination = Path(folder) / (prefix + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
        save_run(destination)
        print("Saved in", destination)

    button.on_click(export)
    display(button, message)
