"""
@author: Andres Peñuela
contact: apenuela@uco.es
"""

def tillage_erosion(dem, slope, curvature, till_depth, BD, a, b, passes, dem_resol=5):
    """Simulates tillage erosion based on the Van Oost et al. (2000) method.
    
    Parameters:
    dem (array-like): Digital Elevation Model (DEM) representing the terrain.
    slope (array-like): Precomputed slope gradient derived from the DEM.
    curvature (array-like): Precomputed curvature (plan or profile) derived from the DEM.
    till_depth (float): Depth of tillage in meters.
    BD (float): Bulk density of the soil in tn/m³.
    a (float): Empirical coefficient related to slope influence on soil translocation.
    b (float): Empirical coefficient representing the baseline translocation rate.
    passes (int): Number of tillage passes, affecting the magnitude of soil movement.
    dem_resol (float, optional): Resolution of the DEM in meters. Default is 5 meters.
    
    Returns:
    SL_till (array-like): Soil erosion/deposition due to tillage in tn/ha/year.
    """

    # Compute the coefficient B, which represents the combined influence of slope and
    # the empirical coefficients 'a' and 'b' on tillage translocation.
    B = a * slope + b

    # Calculate the tillage translocation coefficient (ktill).
    # This value represents the potential for soil movement due to tillage, influenced by
    # the tillage depth, soil bulk density, and the slope's impact (B).
    ktill = - till_depth * BD * B
    
    # Calculate the soil erosion or depostion due to tillage translocation.
    # This is determined by multiplying the translocation coefficient (ktill) by the curvature,
    # the number of tillage passes, and a scaling factor to convert to tn/ha/year.
    # The resulting SL_till represents the soil erosion (positive) or deposition (negative)
    # resulting from the tillage process.
    SL_till = ktill * curvature * passes * 100  # Soil erosion/deposition in tn/ha/year
    
    return SL_till


def redistribution(dem, dx, k, direction="Both axes", response="Linear"):
    """Signed t/ha/yr. Optional teaching law matches linear flux at 10% grade."""
    import numpy as np

    z = np.asarray(dem, dtype=float)
    if z.ndim != 2 or not np.isfinite(z).any():
        raise ValueError("Provide a 2D DEM with valid elevations.")
    k = np.asarray(k, dtype=float)
    if (k.shape not in ((), z.shape) or not np.isfinite(dx) or dx <= 0
            or not np.isfinite(k).all() or (k < 0).any()):
        raise ValueError("Check cell width and transport coefficient.")
    axes = {"Both axes": (0, 1), "East-west": (1,), "North-south": (0,)}
    if response not in ("Linear", "Quadratic"):
        raise ValueError("Choose Linear or Quadratic tillage.")
    loss = np.zeros_like(z)
    for axis in axes[direction]:
        h = np.moveaxis(z, axis, 0)
        balance = np.moveaxis(loss, axis, 0)
        # Count each shared face once. Missing neighbours close the boundary.
        slope = (h[:-1] - h[1:]) / dx
        # A spatial prescription uses one shared flux, limited by the less worked side.
        edge_k = k
        if k.ndim:
            local = np.moveaxis(k, axis, 0)
            edge_k = np.minimum(local[:-1], local[1:])
        transfer = np.where(np.isfinite(slope), edge_k * slope * dx, 0.)
        if response == "Quadratic":
            transfer *= np.where(np.isfinite(slope), np.abs(slope) / .10, 0.)
        balance[:-1] += transfer
        balance[1:] -= transfer
    return np.where(np.isfinite(z), loss * 10000 / dx**2, np.nan)


def explore_tillage(dem, dx, baseline, simulate):
    """Link the selected transect and scenario to maps on a fixed colour scale."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    import numpy as np
    from IPython.display import display

    widths = np.isfinite(dem).sum(axis=1)
    rows = np.flatnonzero(widths >= 2).tolist()
    controls = dict(
        depth=w.FloatSlider(description="Depth (m)", min=.05, max=.35, step=.01, value=.15),
        density=w.FloatSlider(description="BD (t/m³)", min=1., max=1.8, step=.05, value=1.5),
        travel=w.FloatSlider(description="Travel (m)", min=.1, max=2., step=.1, value=1.),
        passes=w.IntSlider(description="Passes/yr", min=0, max=5, value=2),
        direction=w.Dropdown(description="Transport", options=["Both axes", "East-west", "North-south"]),
        row=w.SelectionSlider(description="Row", options=rows, value=int(widths.argmax())))
    for widget in controls.values():
        if hasattr(widget, "continuous_update"):
            widget.continuous_update = False
    limit = max(float(np.nanpercentile(abs(baseline), 98)), 1.e-6)
    x = np.arange(dem.shape[1]) * dx

    def update(row, **settings):
        trial, stats = simulate(**settings)
        fig, ax = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
        for panel, layer, title in zip(ax[0], (baseline, trial), ("Reference", "Your scenario")):
            im = panel.imshow(layer, cmap="RdBu_r", vmin=-limit, vmax=limit,
                              interpolation="nearest")
            panel.axhline(row, color="#242938", lw=1, ls="--")
            panel.set_title(title)
            panel.set_axis_off()
        fig.colorbar(im, ax=ax[0], extend="both", label="t/ha/yr")
        ax[1, 0].plot(x, dem[row], color="#32654c")
        ax[1, 0].set(ylabel="Elevation (m)", title=f"Row {row}  |  Terrain")
        values = trial[row]
        ax[1, 1].bar(x, values, width=dx, color=np.where(values > 0, "#bd392e", "#2066ac"))
        ax[1, 1].axhline(0, color="0.3", lw=.7)
        ax[1, 1].set(ylabel="t/ha/yr", title="Your scenario  |  Signed change")
        for panel in ax[1]:
            panel.set(xlabel="Distance east (m)", xlim=(-dx/2, x[-1]+dx/2))
        plt.show()
        plt.close(fig)
        print(f"k = {stats['k_t_m_yr']:.3f} t/m/yr   |   "
              f"Erosion {stats['erosion_t_yr']:.2f}   |   "
              f"Deposition {stats['deposition_t_yr']:.2f} t/yr")

    out = w.interactive_output(update, controls)
    display(w.VBox([*controls.values(), out]))
    return controls



