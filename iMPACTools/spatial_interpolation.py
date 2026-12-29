import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.optimize import minimize

def idw(points, values, xi, power=2):
    """
    Classic power-based Inverse Distance Weighting (IDW) interpolation over a 2D grid.

    Parameters:
        points : (n, 2) array
            Known data point coordinates.
        values : (n,) array
            Values at the data points.
        xi : tuple of 2D arrays (grid_x, grid_y)
            Coordinates where interpolation is to be computed.
        power : float
            Power parameter for inverse distance weighting (default = 2).

    Returns:
        zi : 2D array
            Interpolated grid of values.
    """
    grid_x, grid_y = xi
    xi_flat = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    
    dists = np.linalg.norm(xi_flat[:, None, :] - points[None, :, :], axis=2)

    # Avoid division by zero by setting minimum distance
    dists[dists == 0] = 1e-10

    # Compute inverse distance weights
    weights = 1.0 / dists**power
    weights_sum = np.sum(weights, axis=1)

    # Compute interpolated values
    zi_flat = np.sum(weights * values[None, :], axis=1) / weights_sum
    zi = zi_flat.reshape(grid_x.shape)

    return zi


def loocv_idw(points, values, power_values=[1, 1.5, 2, 2.5, 3]):
    """
    Perform leave-one-out cross-validation to estimate the uncertainty produced by
    the IDW spatial interpolation
    """

    results = {}

    for p in power_values:
        residuals = []
        for i in range(len(points)):
            # Create leave-one-out dataset
            train_points = np.delete(points, i, axis=0)
            train_values = np.delete(values, i)
            
            # Create single-point grid for test location
            test_grid = (np.array([[points[i, 0]]]), np.array([[points[i, 1]]]))
            
            # Predict left-out value
            pred = idw(train_points, train_values, test_grid, power=p)
            residuals.append(values[i] - pred[0, 0])
        
        # Calculate error metrics
        results[p] = {
            'rmse': np.sqrt(np.mean(np.square(residuals))),
            'mae': np.mean(np.abs(residuals)),
            'residuals': np.array(residuals)
        }
    
    return results

def spatial_uncertainty(points, values, xi, power_range=[1, 1.5, 2, 2.5, 3]):
    """
    Generate spatial uncertainty map through ensemble modeling
    """

    # Create interpolation grid
    grid_x, grid_y = xi
    
    # Generate ensemble predictions
    predictions = []
    for p in power_range:
        pred_grid = idw(points, values, xi, power=p)
        predictions.append(pred_grid)
    
    # Calculate standard deviation across parameter variations
    uncertainty = np.std(predictions, axis=0)
    uncertainty_grid = uncertainty.reshape(grid_x.shape)
    
    return uncertainty_grid
    
### Kriging ###

# Variogram models
def spherical_variogram(h, sill, range_):
    h = np.asarray(h)
    return sill * (1.5 * (h / range_) - 0.5 * (h / range_)**3) * (h <= range_) + sill * (h > range_)

def gaussian_variogram(h, sill, range_):
    return sill * (1 - np.exp(-(h**2 / range_**2)))

def exponential_variogram(h, sill, range_):
    return sill * (1 - np.exp(-h / range_))

# Kriging interpolation
def ordinary_kriging(points, values, xi, variogram_model, sill=1, range_=0.0, num_bins=20,
                     plot=True):
    """Ordinary kriging with zero nugget. Set range_=0 to fit both parameters.

    Distances and range use the units of points. The last row/column of the
    augmented variogram system enforces unit-sum weights. Solve the transposed
    system once for the responses instead of allocating weights per grid cell.
    """
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(points) != len(values) or len(points) < 2 or not np.isfinite(values).all():
        raise ValueError("Provide at least two finite measurements paired with coordinates.")
    dists = pdist(points)
    if not np.isfinite(dists).all() or dists.min() <= 0:
        raise ValueError("Provide distinct finite coordinates.")
    if range_ < 0 or num_bins < 1:
        raise ValueError("Use a nonnegative range and a positive bin count.")
    distance = squareform(dists)
    semi = pdist(values[:, None], metric="sqeuclidean") / 2
    edges = np.linspace(0, dists.max(), num_bins + 1)
    bins = np.minimum(np.searchsorted(edges, dists, side="right") - 1, num_bins - 1)
    centres = (edges[:-1] + edges[1:]) / 2
    counts = np.bincount(bins, minlength=num_bins)
    present = counts > 0
    empirical = np.bincount(bins, weights=semi, minlength=num_bins)[present] / counts[present]
    if range_ == 0:
        # Fit in dimensionless units to handle both small K values and elevation.
        scale = np.var(values)
        if scale == 0:
            sill, range_ = 0., dists.max()
        else:
            def objective(params):
                fitted = variogram_model(centres[present] / dists.max(), *params)
                return np.mean((fitted - empirical / scale)**2)
            result = minimize(objective, [1., .35], bounds=[(1e-8, None), (.01, 3.)])
            if not result.success:
                raise ValueError("Variogram fit failed. Try a manual range.")
            sill, range_ = result.x * [scale, dists.max()]
    if sill <= 0 and np.ptp(values) > 0:
        raise ValueError("Use a positive sill for nonconstant observations.")
    if plot:
        h = np.linspace(0, dists.max(), 200)
        fig, ax = plt.subplots(figsize=(7, 3), constrained_layout=True)
        ax.scatter(centres[present], empirical, color="#c65c21", label="Observed pairs by bin")
        ax.plot(h, variogram_model(h, sill, range_), color="#116c65", label="Model")
        ax.set(xlabel="Distance (coordinate units)", ylabel="Semivariance")
        ax.legend()
        plt.show()
    # With no nugget, scaling all semivariances by the sill cancels out.
    system = np.ones((len(values)+1, len(values)+1))
    system[:-1, :-1] = variogram_model(distance, 1., range_)
    system[-1, -1] = 0
    mean = values.mean()
    coef = np.linalg.lstsq(system.T, np.r_[values - mean, 0.], rcond=1e-12)[0]
    gx, gy = xi
    query = np.column_stack((gx.ravel(), gy.ravel()))
    gamma = variogram_model(cdist(query, points), 1., range_)
    prediction = mean + coef[-1] + gamma @ coef[:-1]
    return prediction.reshape(gx.shape), sill, range_
