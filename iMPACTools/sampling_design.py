"""Equal-budget designs and diagnostics for the iMPACT soil sampling lesson."""
from types import SimpleNamespace
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from rasterio.transform import xy
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp

from .catchment_maps import read_aligned_maps, cell_area_ha
from .optimized_sampling import classify_raster

FILES = {"dem": "topo/dem_catchment.tif", "slope": "topo/slope.tif",
         "flow": "flow/flow_acc_D8.tif", "mask": "flow/stream_mask_D8.tif"}
METHODS = ["Random", "Grid", "Stratified", "cLHS"]
COLORS = ["#8062a4", "#3577a0", "#ce6125", "#087867"]


def load(folder):
    layers, grid = read_aligned_maps(folder, FILES)
    valid = np.logical_and.reduce([np.isfinite(v) for v in layers.values()])
    valid &= (layers["flow"] >= 0) & (layers["slope"] >= 0)
    rows, cols = np.where(valid)
    x, y = xy(grid["transform"], rows, cols, offset="center")
    flow = layers["flow"][valid]
    features = np.column_stack([100*layers["slope"][valid], np.log1p(flow)])
    return SimpleNamespace(site=folder.name, grid=grid, valid=valid, rows=rows, cols=cols,
                           dem=np.where(valid, layers["dem"], np.nan), flow=flow, X=features,
                           coords=np.column_stack([x, y]), area=valid.sum()*cell_area_ha(grid))


def joint_classes(X, bins):
    codes = [classify_raster(v, bins)[0] for v in X.T]
    return codes[0] * bins + codes[1]


def show_classes(data, bins):
    labels = joint_classes(data.X, bins)
    counts = np.bincount(labels, minlength=bins*bins).reshape(bins, bins)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for ax, values, title in zip(axes, data.X.T, ["Slope (%)", "log(1 + D8 cells)"]):
        ax.hist(values, bins=32, color="#12746a", edgecolor="white", lw=.4)
        for edge in np.unique(classify_raster(values, bins)[1]):
            ax.axvline(edge, ls="--", color="#983e15")
        ax.set(xlabel=title, ylabel="Eligible cells")
    ax = axes[2]
    ax.imshow(counts, cmap="YlGnBu", origin="lower")
    for (r, c), count in np.ndenumerate(counts):
        ax.text(c, r, str(count), ha="center", va="center", fontsize=8,
                color="white" if count > counts.max()*.55 else "#123041")
    ax.set(xlabel="Flow class", ylabel="Slope class", title="Cells per stratum",
           xticks=np.arange(bins), yticks=np.arange(bins))
    plt.show()


def stratified(labels, n, rng):
    groups, counts = np.unique(labels, return_counts=True)
    quotas = n * counts / counts.sum()
    allocation = np.floor(quotas).astype(int)
    # Resolve equal remainders with a seeded draw.
    order = np.lexsort((rng.random(len(groups)), -(quotas-allocation)))
    allocation[order[:n-allocation.sum()]] += 1
    return np.concatenate([rng.choice(np.flatnonzero(labels == g), k, replace=False)
                           for g, k in zip(groups, allocation)])


def regular_grid(data, n):
    # Find the widest square lattice with at least n eligible intersections.
    # Among feasible origins at that spacing, use the smallest overshoot.
    max_step = int(np.ceil(np.sqrt(len(data.X)/n))) + 4
    for step in range(max_step, 0, -1):
        phases = (data.rows % step) * step + data.cols % step
        counts = np.bincount(phases)
        valid = np.flatnonzero(counts >= n)
        if len(valid):
            phase = valid[counts[valid].argmin()]
            indices = np.flatnonzero(phases == phase)
            return indices[np.floor((np.arange(n)+.5)*len(indices)/n).astype(int)]


def correlation(X):
    a, b = X.T - X.mean(axis=0)[:, None]
    scale = np.sqrt((a @ a)*(b @ b))
    return (a @ b)/scale if scale > 0 else np.nan


def objective(X, n, weight):
    # Tied flow values must stay together. Match actual cell proportions.
    codes = np.array([classify_raster(v, n)[0] for v in X.T])
    target = np.array([np.bincount(c, minlength=n) for c in codes]) / len(X)
    target_r = correlation(X)
    def score(idx):
        observed = np.array([np.bincount(c[idx], minlength=n) for c in codes]) / n
        mismatch = np.abs(observed - target).sum()/4
        r = correlation(X[idx])
        gap = abs(target_r-r)/2 if np.isfinite(r) else 1.
        return mismatch + weight * gap
    return score


def clhs(X, initial, iterations, temperature, weight, seed):
    """Continuous-variable cLHS variant with one-for-one annealed exchanges."""
    rng = np.random.RandomState(seed)
    current = initial.copy()
    pool = np.setdiff1d(np.arange(len(X)), current)
    score = objective(X, len(current), weight)
    cost = best_cost = score(current)
    best = current.copy()
    history = [(cost, best_cost)]
    for t in np.geomspace(temperature, temperature*1e-3, iterations):
        i, j = rng.randint(len(current)), rng.randint(len(pool))
        trial = current.copy()
        trial[i] = pool[j]
        candidate = score(trial)
        if candidate <= cost or rng.random() < np.exp((cost-candidate)/t):
            pool[j] = current[i]
            current, cost = trial, candidate
            if cost < best_cost:
                best, best_cost = current.copy(), cost
        history.append((cost, best_cost))
    return best, np.asarray(history)


def compare(data, n=30, bins=4, seed=42, iterations=2000, temperature=.05, weight=.5):
    if not 3 <= n < len(data.X):
        raise ValueError("Choose at least three sites and leave at least one candidate unused.")
    labels = joint_classes(data.X, bins)
    initial = np.random.RandomState(seed).choice(len(labels), n, replace=False)
    optimized, history = clhs(data.X, initial, iterations, temperature, weight, seed+1)
    designs = dict(zip(METHODS, [initial, regular_grid(data, n),
                                  stratified(labels, n, np.random.RandomState(seed)), optimized]))
    rows = []
    for name, idx in designs.items():
        assert len(idx) == len(np.unique(idx)) == n
        distances = cKDTree(data.coords[idx]).query(data.coords)[0]
        gaps = [ks_2samp(v, v[idx]).statistic for v in data.X.T]
        rows.append([name, n, len(np.unique(labels[idx])), *gaps, correlation(data.X[idx]),
                     np.percentile(distances, 95), distances.max()])
    metrics = pd.DataFrame(rows, columns=["Design", "N", "Strata", "Slope KS", "Flow KS",
                                          "Sample r", "P95 m", "Max m"]).set_index("Design")
    return dict(designs=designs, labels=labels, metrics=metrics, history=history,
                settings=dict(site=data.site, crs=str(data.grid["crs"]), n=n, bins=bins,
                              seed=seed, iterations=iterations, temperature=temperature, weight=weight))


def maps_panel(data, result):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    for ax, (name, idx), color in zip(axes.flat, result["designs"].items(), COLORS):
        ax.imshow(data.dem, cmap="Greys", alpha=.38)
        ax.scatter(data.cols[idx], data.rows[idx], s=21, color=color, ec="white", lw=.45)
        ax.set_title(f"{name} · {len(idx)} sites", fontsize=11)
        ax.set_axis_off()
    plt.show()
    print(f"Occupied strata in orchard: {len(np.unique(result['labels']))} | Terrain r: {correlation(data.X):.3f}")
    display(result["metrics"].round(3))


def diagnostics(data, result):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, values, title in zip(axes, data.X.T, ["Slope (%)", "log(1 + D8 cells)"]):
        for name, idx, color in zip(["Orchard"]+METHODS,
                                    [np.arange(len(values))]+list(result["designs"].values()),
                                    ["#233642"]+COLORS):
            ax.step(np.sort(values[idx]), np.arange(1, len(idx)+1)/len(idx), where="post",
                    label=name, color=color, lw=2 if name=="Orchard" else 1.2)
        ax.set(xlabel=title, ylabel="Cumulative fraction")
    axes[0].legend(fontsize=7)
    axes[2].plot(result["history"][:, 0], color="#acbcca", label="Current")
    axes[2].plot(result["history"][:, 1], color="#116c65", label="Best")
    axes[2].set(xlabel="Attempted swaps", ylabel="cLHS objective")
    axes[2].legend(fontsize=8)
    plt.show()


def design_lab(data):
    controls = dict(n=widgets.IntSlider(description="Sites", min=10, max=150, step=5, value=30),
                    bins=widgets.IntSlider(description="Classes", min=2, max=6, value=4),
                    seed=widgets.IntSlider(description="Seed", min=0, max=100, value=42),
                    iterations=widgets.Dropdown(description="Swaps", options=[500, 2000, 5000, 10000], value=2000),
                    temperature=widgets.FloatLogSlider(description="Start temp.", min=-3, max=0, value=.05),
                    weight=widgets.FloatSlider(description="Corr. weight", min=0, max=2, step=.1, value=.5))
    button = widgets.Button(description="Compare designs", button_style="success")
    output = widgets.Output()
    result = {}

    @output.capture(clear_output=True, wait=True)
    def run(_):
        button.disabled = True
        try:
            settings = {k: v.value for k,v in controls.items()}
            updated = compare(data, **settings)
            print(f"{data.site} | " + " · ".join(f"{k}={v:g}" for k,v in settings.items()))
            maps_panel(data, updated)
            diagnostics(data, updated)
            result.update(updated)
        finally:
            button.disabled = False
    button.on_click(run)
    boxes = list(controls.values())
    display(widgets.VBox([widgets.HBox(boxes[i:i+2]) for i in range(0,6,2)] + [button,output]))
    run(None)
    return result


def field_table(data, result, method):
    idx = result["designs"][method]
    return pd.DataFrame(dict(ID=[f"S{i+1:03d}" for i in range(len(idx))],
                             X=data.coords[idx, 0], Y=data.coords[idx, 1],
                             Z=np.full(len(idx), np.nan), row=data.rows[idx], col=data.cols[idx],
                             slope_pct=data.X[idx, 0], flow_cells=data.flow[idx],
                             stratum=result["labels"][idx]))


def inspect_plan(data, result):
    method = widgets.ToggleButtons(options=METHODS, value="cLHS")
    point = widgets.Dropdown(description="Point", options=[(f"S{i+1:03d}", i)
                            for i in range(result["settings"]["n"])])
    def show(design, i):
        idx = result["designs"][design]
        chosen = idx[i]
        distances = cKDTree(data.coords[idx]).query(data.coords)[0]
        gap = distances.argmax()
        layer = np.full(data.valid.shape, np.nan)
        layer[data.valid] = distances
        fig, (ax, xyplot) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        im = ax.imshow(layer, cmap="YlOrRd", vmin=0, vmax=result["metrics"]["Max m"].max())
        fig.colorbar(im, ax=ax, orientation="horizontal", shrink=.85, pad=.03,
                     label="Distance to nearest sample (m)")
        ax.scatter(data.cols[idx], data.rows[idx], s=18, color="#17394b")
        ax.scatter(data.cols[gap], data.rows[gap], marker="*", color="#fff4b6", ec="#192f46", s=140)
        ax.scatter(data.cols[chosen], data.rows[chosen], facecolors="none", ec="#692096", s=145, lw=2)
        ax.set_axis_off()
        ax.set_title(design + " · largest gap marked by a star")
        xyplot.scatter(*data.X.T, color="#bdced1", s=4, alpha=.3)
        xyplot.scatter(*data.X[idx].T, color="#17394b", s=20)
        xyplot.scatter(*data.X[chosen], facecolors="none", ec="#692096", s=145, lw=2)
        xyplot.set(xlabel="Slope (%)", ylabel="log(1 + D8 cells)", title="Terrain at the same locations")
        plt.show()
        display(field_table(data, result, design).iloc[[i]].drop(columns="Z").round(2))
    output = widgets.interactive_output(show, dict(design=method, i=point))
    display(widgets.VBox([method, point, output]))
    return method


def export(destination, data, result, method, test):
    destination.mkdir(parents=True, exist_ok=False)
    plan = field_table(data, result, method)
    plan.to_csv(destination / "field_plan.csv", index=False)
    plan[["ID", "X", "Y", "Z"]].to_excel(destination / "measurements.xlsx", index=False)
    result["metrics"].join(test).to_csv(destination / "comparison.csv")
    pd.DataFrame([dict(result["settings"], method=method)]).to_csv(destination / "settings.csv", index=False)
    pd.DataFrame(result["history"], columns=["current", "best"]).to_csv(
        destination / "optimisation.csv", index_label="iteration")
