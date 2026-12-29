"""Interactive diagnostics for iMPACT-Test 6."""
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import calibration


def practice_lab(score):
    """Distort an invented sequence while keeping the noise pattern reproducible."""
    obs = np.array([18., 24., 36., 22., 14., 52., 31., 26., 42., 15., 29., 21.])
    noise = np.random.RandomState(42).normal(size=len(obs))
    noise = (noise - noise.mean()) / noise.std()
    def slider(label, lo, hi, step, value):
        return widgets.FloatSlider(description=label, min=lo, max=hi, step=step,
                                   value=value, continuous_update=False)
    scale = slider("Multiplier", 0, 2, .05, 1)
    offset = slider("Offset", -10, 20, 1, 0)
    scatter = slider("Noise SD", 0, 12, 1, 0)
    spike = slider("Peak error", 0, 60, 2, 0)
    shift = widgets.Checkbox(description="Move peak one year later", value=False)
    controls = [scale, offset, scatter, spike, shift]
    out = widgets.Output()
    busy = [False]

    @out.capture(clear_output=True, wait=True)
    def draw(_=None):
        if busy[0]:
            return
        pred = scale.value * obs + offset.value + scatter.value * noise
        peak = obs.argmax()
        pred[peak] += spike.value
        if shift.value:
            pred[[peak, peak+1]] = pred[[peak+1, peak]]
        pred = np.maximum(0, pred)
        years = np.arange(1, len(obs)+1)
        fig, (line, xy) = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        line.plot(years, obs, "o-", color="#183b48", label="Observed")
        line.plot(years, pred, "x--", color="#ce5a21", label="Predicted")
        line.set(xlabel="Illustrative year", ylabel="Loss (t/ha/yr)", xticks=years, ylim=(0, None))
        line.legend(fontsize=8)
        scatter_panel(xy, obs, pred)
        plt.show()
        display(pd.DataFrame([score(obs, pred)], index=["Experiment"]).round(3))
        print(f"Sum of annual losses · observed {obs.sum():.1f} | predicted {pred.sum():.1f} t/ha")

    def preset(label, values):
        button = widgets.Button(description=label, layout=widgets.Layout(width="auto"))
        def apply(_):
            busy[0] = True
            try:
                for control, value in zip(controls, values):
                    control.value = value
            finally:
                busy[0] = False
            draw()
        button.on_click(apply)
        return button

    buttons = [preset("Perfect", [1, 0, 0, 0, False]), preset("Double", [2, 0, 0, 0, False]),
               preset("Late peak", [1, 0, 0, 0, True]), preset("+4 every year", [1, 4, 0, 0, False]),
               preset("+48 once", [1, 0, 0, 48, False])]
    for control in controls:
        control.observe(draw, names="value")
    display(widgets.VBox([widgets.HBox(buttons), widgets.HBox([scale, offset]),
                          widgets.HBox([scatter, spike]), shift, out]))
    draw()


def scatter_panel(ax, obs, pred, selected=None):
    high = max(np.max(obs), np.max(pred), 1.) * 1.07
    ax.plot([0, high], [0, high], "--", color="#597588", label="1:1")
    ax.scatter(obs, pred, color="#10786c", s=32)
    if selected is not None:
        ax.scatter(obs[selected], pred[selected], s=145, facecolors="none",
                   edgecolors="#542785", lw=2)
    ax.set(xlabel="Target (t/ha/yr)", ylabel="Predicted (t/ha/yr)",
           xlim=(0, high), ylim=(0, high), aspect="equal")
    ax.legend(fontsize=8)


def western_points(folder, maps, source):
    """Reproduce notebook 9's locations and noise, keeping eastern targets off screen."""
    points = calibration.sample_points(folder, maps, source)
    potential = 700. * points.K * points.LS
    if source == calibration.SYNTHETIC:
        points["target"] = calibration.practice_loss(potential, seed=42)
    else:
        points["target"] = points.Z
    return points.loc[points.fit, ["ID", "X", "Y", "row", "col", "K", "LS", "target"]].reset_index(drop=True)


def spatial_lab(maps, data, score):
    obs = data.target.to_numpy()
    pred = data.prediction.to_numpy()
    errors = pred - obs
    choices = [(str(name), i) for i, name in enumerate(data.ID)]
    menu = widgets.Dropdown(description="Point", options=choices)
    worst = widgets.Button(description="Largest miss")
    worst.on_click(lambda _: setattr(menu, "value", int(np.argmax(abs(errors)))))
    bound = max(float(np.max(abs(errors))), 1e-10)

    def update(index):
        row = data.iloc[index]
        fig, (ax, xy) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        ax.imshow(np.where(maps.valid, 1., np.nan), cmap="Greys", vmin=0, vmax=6)
        dots = ax.scatter(data.col, data.row, c=errors, cmap="RdBu_r", vmin=-bound, vmax=bound,
                          edgecolors="#314553", s=54, linewidths=.6)
        ax.scatter(row.col, row.row, s=170, facecolors="none", edgecolors="#542785", lw=2)
        ax.set_axis_off()
        ax.set_title("Western points · signed errors")
        fig.colorbar(dots, ax=ax, orientation="horizontal", pad=.04, shrink=.88,
                     label="Predicted minus target (t/ha/yr)")
        scatter_panel(xy, obs, pred, index)
        plt.show()
        print(f"{row.ID} | Target {row.target:.2f} | Prediction {row.prediction:.2f} | "
              f"Error {errors[index]:+.2f} t/ha/yr")
        keep = np.arange(len(data)) != index
        display(pd.DataFrame([score(obs, pred), score(obs[keep], pred[keep])],
                             index=["All western points", f"Without {row.ID}"]).round(3))
        if errors @ errors > 0:
            print(f"This point contributes {errors[index]**2/(errors @ errors):.1%} of squared error.")

    output = widgets.interactive_output(update, dict(index=menu))
    display(widgets.VBox([widgets.HBox([menu, worst]), output]))
    return menu


def save_run(destination, data, metrics, metadata):
    destination.mkdir(parents=True, exist_ok=False)
    data.to_csv(destination / "point_errors.csv", index=False)
    metrics.to_csv(destination / "metrics.csv", index_label="Model")
    pd.DataFrame([metadata]).to_csv(destination / "settings.csv", index=False)
