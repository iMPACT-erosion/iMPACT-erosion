"""Point sampling and interactive displays for the RUSLE calibration lesson."""
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from rasterio.transform import rowcol

SYNTHETIC = "Practice · simulated loss at Pu locations"


def choose_targets(folder):
    choices = [SYNTHETIC]
    for path in sorted((Path(folder) / "soil_loss").glob("SL_*.xlsx")):
        if path.stem in ("SL_Pu", "SL_Cs", "SL_TreeMounds"):
            choices.append(path.stem)
    selector = widgets.Dropdown(options=choices, description="Targets", layout={"width": "440px"})
    display(selector)
    return selector


def sample_points(folder, maps, source):
    """Match point centres to raster cells without interpolating the targets."""
    name = "SL_Pu" if source == SYNTHETIC else source
    sheet = "biological" if name == "SL_TreeMounds" else "1"
    frame = pd.read_excel(Path(folder) / "soil_loss" / (name + ".xlsx"),
                          sheet_name=sheet, usecols=["ID", "X", "Y", "Z"])
    count = len(frame)
    for key in ["X", "Y", "Z"]:
        frame[key] = pd.to_numeric(frame[key], errors="coerce")
    frame = frame.dropna(subset=["ID", "X", "Y"]).copy()
    frame = frame[np.isfinite(frame.X) & np.isfinite(frame.Y)].copy()
    frame["row"], frame["col"] = rowcol(maps.grid["transform"], frame.X, frame.Y)
    h, w = maps.valid.shape
    frame = frame[frame.row.between(0, h-1) & frame.col.between(0, w-1)].copy()
    indices = (frame.row.to_numpy(), frame.col.to_numpy())
    frame["K"], frame["LS"] = maps.K[indices], maps.LS[indices]
    frame = frame[maps.valid[indices]].copy()
    if source != SYNTHETIC:
        frame = frame[np.isfinite(frame.Z) & (frame.Z >= 0)].copy()
    else:
        frame = frame.drop(columns="Z")
    frame = frame.sort_values("X").reset_index(drop=True)
    # Keep an entire raster column on one side of the spatial split.
    frame["fit"] = frame.col <= frame.col.quantile(.70)
    if min(frame.fit.sum(), (~frame.fit).sum()) < 2:
        raise ValueError("This spatial split needs at least two points in each group.")
    print(f"{name}.xlsx · {sheet} | {count} rows | {count-len(frame)} excluded")
    print(f"West: {frame.fit.sum()} calibration points | East: {(~frame.fit).sum()} held out")
    return frame


def practice_loss(potential, seed=42):
    """A reproducible exercise with positive noise and a hidden cover factor."""
    noise = np.random.RandomState(seed).uniform(.80, 1.20, len(potential))
    return .135 * potential * noise


def point_map(ax, maps, points, selected=None):
    ax.imshow(np.where(maps.valid, 1., np.nan), cmap="Greys", vmin=0, vmax=6)
    for flag, color, label in [(True, "#10796e", "Fit"), (False, "#b45a24", "Held out")]:
        group = points[points.fit == flag]
        ax.scatter(group.col, group.row, s=28, color=color, label=label)
    if selected is not None:
        ax.scatter(selected.col, selected.row, s=135, facecolors="none",
                   edgecolors="#142f60", linewidths=2)
    ax.set_axis_off()
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Sampling locations · west to east")


def manual_lab(maps, points, score, site):
    fit = points[points.fit]
    slider = widgets.FloatSlider(description="C", min=0, max=1, step=.001, value=.20,
                                 readout_format=".3f", continuous_update=False,
                                 layout={"width": "440px"})
    pick = widgets.Dropdown(description="Point", options=[(str(r.ID), i) for i, r in fit.iterrows()])
    reset = widgets.Button(description="Reset C")
    reset.on_click(lambda _: setattr(slider, "value", .20))
    history = []

    def inspect(c, index):
        pred = c * fit.potential
        error = score(c, fit)
        history.append((error, c))
        best, best_c = min(history)
        row = fit.loc[index]
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        point_map(left, maps, points, row)
        high = max(pred.max(), fit.target.max()) * 1.05
        right.plot([0, high], [0, high], "--", color="#6e8491", label="Perfect fit")
        right.scatter(fit.target, pred, c="#10796e")
        right.scatter(row.target, c*row.potential, s=130, facecolors="none",
                      edgecolors="#142f60", linewidths=2)
        right.set(xlabel="Target (t/ha/yr)", ylabel="Predicted (t/ha/yr)",
                  title=f"{site} · Calibration only", xlim=(0, high), ylim=(0, high))
        right.legend(fontsize=8)
        plt.show()
        print(f"{row.ID} | Target {row.target:.2f} | Predicted {c*row.potential:.2f} | "
              f"Residual {c*row.potential-row.target:+.2f} t/ha/yr")
        print(f"RMSE: {error:.2f} | Best tried: {best:.2f} t/ha/yr at C = {best_c:.3f}")

    output = widgets.interactive_output(inspect, dict(c=slider, index=pick))
    display(widgets.VBox([widgets.HBox([pick, reset]), slider, output]))
    return slider


def loss_curve(fit, candidates, score, manual, automatic):
    errors = [score(c, fit) for c in candidates]
    fig, ax = plt.subplots(figsize=(8, 3.2), constrained_layout=True)
    ax.plot(candidates, errors, color="#10796e")
    for c, name, color, marker in [(manual, "Manual", "#c65c21", "o"),
                                    (automatic, "Automatic", "#153454", "x")]:
        ax.scatter(c, score(c, fit), color=color, label=f"{name} · {c:.4f}",
                   marker=marker, s=80, zorder=4)
    ax.set(xlabel="Cover management factor C", ylabel="Calibration RMSE (t/ha/yr)")
    ax.legend()
    plt.show()


def compare(points, factors, score):
    rows = []
    for group, data in [("West · fit", points[points.fit]), ("East · check", points[~points.fit])]:
        for label, c in factors.items():
            residual = c * data.potential - data.target
            rows.append([group, label, c, score(c, data), residual.abs().mean(), residual.mean()])
    table = pd.DataFrame(rows, columns=["Group", "Method", "C", "RMSE", "MAE", "Bias"])
    display(table.round(4))
    return table


def save_results(destination, points, table, metadata):
    destination.mkdir(parents=True, exist_ok=False)
    points.to_csv(destination / "points.csv", index=False)
    table.to_csv(destination / "metrics.csv", index=False)
    pd.DataFrame([metadata]).to_csv(destination / "settings.csv", index=False)
