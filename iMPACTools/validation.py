"""Data selection and displays for the iMPACT-Test validation lesson."""
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import calibration


def choose_run(root, site):
    options = []
    results = root / "iMPACT-Test" / "results"
    for folder in sorted(results.glob(site + "_Calibration_*"), reverse=True):
        if all((folder / f).is_file() for f in ("points.csv", "settings.csv")):
            options.append(("Saved · " + folder.name, folder))
    options.append(("Reproduce · " + calibration.SYNTHETIC, calibration.SYNTHETIC))
    for file in sorted((root / "Case_studies" / site / "soil_loss").glob("SL_*.xlsx")):
        if file.stem in ("SL_Cs", "SL_Pu", "SL_TreeMounds"):
            options.append(("Exploratory · " + file.stem, file.stem))
    menu = widgets.Dropdown(options=options, description="Run", layout={"width": "520px"})
    display(menu)
    return menu


def load_run(root, site, maps, choice, fit_c):
    if isinstance(choice, Path):
        meta = pd.read_csv(choice / "settings.csv").iloc[0].to_dict()
        points = pd.read_csv(choice / "points.csv", dtype={"ID": str})
        if meta["site"] != site or not pd.api.types.is_bool_dtype(points.fit):
            raise ValueError("Check the saved site and fit column from notebook 9.")
        if not (points.row.between(0, maps.valid.shape[0]-1).all()
                and points.col.between(0, maps.valid.shape[1]-1).all()):
            raise ValueError("The saved locations fall outside this grid.")
        rc = (points.row.to_numpy(), points.col.to_numpy())
        expected = meta["R"] * maps.K[rc] * maps.LS[rc] * meta["P"]
        if not np.allclose(points.potential, expected):
            raise ValueError("Maps have changed. Recreate the calibration in notebook 9.")
        if not np.isclose(meta["Automatic"], fit_c(points[points.fit])):
            raise ValueError("The saved automatic C does not match the western calibration.")
        meta["run"] = choice.name
    else:
        points = calibration.sample_points(root / "Case_studies" / site, maps, choice)
        points["potential"] = 700. * points.K * points.LS
        practice = choice == calibration.SYNTHETIC
        points["target"] = calibration.practice_loss(points.potential, seed=42) if practice else points.Z
        meta = dict(site=site, source=choice, R=700., P=1., Initial=.20,
                    Automatic=fit_c(points[points.fit]), run="Reproduced",
                    seed=42 if practice else None)
    if not np.isfinite(points[["potential", "target"]]).all().all() or (points.potential <= 0).any():
        raise ValueError("This relative-error exercise requires finite targets and positive potential.")
    if min(points.fit.sum(), (~points.fit).sum()) < 2:
        raise ValueError("At least two points per group are needed.")
    factors = {k: meta[k] for k in ("Initial", "Manual", "Automatic") if k in meta}
    print(f"{site} · {meta['source']} | West: {points.fit.sum()} | East: {(~points.fit).sum()}")
    print("   ".join(f"{key} C = {v:.5f}" for key, v in factors.items()))
    return points, meta, factors


def compare_intervals(data, mean_draws, new_draws, level):
    tail = (100 - level) / 2
    table = data[["ID", "X", "Y", "row", "col", "target", "prediction"]].copy()
    for name, draws in [("mean", mean_draws), ("prediction", new_draws)]:
        lo, hi = np.percentile(draws, [tail, 100-tail], axis=0)
        table[name + "_low"] = lo
        table[name + "_high"] = hi
    table["covered"] = (table.target >= table.prediction_low) & (table.target <= table.prediction_high)
    table["width"] = table.prediction_high - table.prediction_low
    return table


def interval_lab(maps, points, east, mean_draws, new_draws):
    level = widgets.SelectionSlider(options=[50, 60, 70, 80, 90, 95, 99], value=90,
                                    description="Level (%)", continuous_update=False)
    point = widgets.Dropdown(options=[(str(r.ID), i) for i, r in east.iterrows()], description="Point")
    reveal = widgets.Checkbox(value=False, description="Reveal eastern targets")
    def draw(percent, index, visible):
        table = compare_intervals(east, mean_draws, new_draws, percent)
        row = table.loc[index]
        height = max(4.2, .38 * len(table))
        fig, (left, ax) = plt.subplots(1, 2, figsize=(11, height), constrained_layout=True)
        calibration.point_map(left, maps, points, row)
        y = np.arange(len(table))
        ax.axhspan(table.index.get_loc(index)-.38, table.index.get_loc(index)+.38, color="#e8eef5")
        ax.hlines(y, table.prediction_low, table.prediction_high, lw=8,
                  color="#9bd5c8", label="New observation")
        ax.hlines(y, table.mean_low, table.mean_high, lw=3, color="#0b5961", label="Mean response")
        ax.scatter(table.prediction, y, s=22, color="#142f60", zorder=4, label="Fitted")
        if visible:
            ax.scatter(table.target, y, marker="x", s=48, color="#ba4217", zorder=5, label="Target")
        ax.set_yticks(y)
        ax.set_yticklabels(table.ID)
        ax.invert_yaxis()
        ax.set(xlabel="Annual soil loss (t/ha/yr)", title=f"Eastern points · {percent}% intervals")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, fontsize=8)
        plt.show()
        print(f"{row.ID} | Fitted {row.prediction:.2f} | Prediction interval "
              f"[{row.prediction_low:.2f}, {row.prediction_high:.2f}] t/ha/yr")
        if visible:
            print(f"Target {row.target:.2f} · {'Inside' if row.covered else 'Outside'} | "
                  f"Covered {table.covered.sum()}/{len(table)} ({table.covered.mean():.1%}) | "
                  f"Mean width {table.width.mean():.2f} t/ha/yr")
    output = widgets.interactive_output(draw, dict(percent=level, index=point, visible=reveal))
    display(widgets.VBox([widgets.HBox([point, level]), reveal, output]))
    return level


def block_plot(points, maps, scores):
    colors = ["#12746a", "#c65c21", "#365283"]
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    ax.imshow(np.where(maps.valid, 1., np.nan), cmap="Greys", vmin=0, vmax=6)
    for i, name in enumerate(scores.zone):
        p = points[points.zone == name]
        ax.scatter(p.col, p.row, color=colors[i], s=28)
    ax.set_axis_off()
    ax.set_title("Three spatial folds")
    bars.bar(scores.zone, scores.RMSE, color=colors)
    bars.set(ylabel="Held-out RMSE (t/ha/yr)", title="Which zone transfers poorly?")
    plt.show()


def save_run(destination, metadata, summary, table, folds, points):
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in [("settings", pd.DataFrame([metadata])), ("metrics", summary),
                       ("intervals", table), ("spatial_folds", folds), ("predictions", points)]:
        data.to_csv(destination / (name + ".csv"), index=False)
