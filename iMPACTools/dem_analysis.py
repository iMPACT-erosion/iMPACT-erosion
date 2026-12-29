"""
@author: Andres Peñuela
contact: apenuela@uco.es
"""

import numpy as np
from scipy.ndimage import sobel

def slope_gradient(dem, dem_resol=5):
    """Calculate the slope gradient using the elevation data."""
    # Use numpy's gradient function to compute the slope in x and y directions
    dx, dy = np.gradient(dem, dem_resol)
    # Calculate the magnitude of the gradient
    slope = np.sqrt(dx**2 + dy**2)
    return slope

def profile_curvature(dem, dem_resol=5):
    """Calculate profile curvature from a DEM. Profile curvature is calculated based 
    on the curvature of the land surface in the direction of the steepest slope

    - Positive Profile Curvature: Indicates concave slopes along the steepest descent, 
    where water and soil are likely to accumulate, leading to deposition.
    - Negative Profile Curvature: Indicates convex slopes along the steepest descent, 
    where soil is more likely to erode.
    """
    
    # Calculate the first partial derivatives (using central differences)
    dz_dx = np.gradient(dem, dem_resol, axis=1)
    dz_dy = np.gradient(dem, dem_resol, axis=0)
    
    # Calculate the second partial derivatives
    d2z_dx2 = np.gradient(dz_dx, dem_resol, axis=1)
    d2z_dy2 = np.gradient(dz_dy, dem_resol, axis=0)
    d2z_dxdy = np.gradient(dz_dx, dem_resol, axis=0)
    
    # Calculate the profile curvature
    numerator = d2z_dx2 * dz_dx**2 + d2z_dy2 * dz_dy**2 + 2 * dz_dx * dz_dy * d2z_dxdy
    denominator = (dz_dx**2 + dz_dy**2) * np.sqrt(dz_dx**2 + dz_dy**2)
    profile_curvature = numerator / denominator
    
    return profile_curvature

def plan_curvature(dem, dem_resol=5):
    """
    Calculate plan curvature from a DEM. 
    Plan curvature can be calculated from a Digital Elevation Model (DEM) 
    using the derivatives of the elevation data. The calculation involves
    determining the curvature of the surface in the horizontal plane 
    (perpendicular to the slope). Here's a step-by-step approach to calculate 
    plan curvature:
    - Positive Plan Curvature: Indicates converging terrain (e.g., valleys), 
      where materials tend to accumulate.
    - Negative Plan Curvature: Indicates diverging terrain (e.g., ridges), 
      where materials tend to spread out, leading to potential erosion
    """
    
    # Calculate the first partial derivatives (using central differences)
    dz_dx = np.gradient(dem, dem_resol, axis=1)
    dz_dy = np.gradient(dem, dem_resol, axis=0)
    
    # Calculate the second partial derivatives
    d2z_dx2 = np.gradient(dz_dx, dem_resol, axis=1)
    d2z_dy2 = np.gradient(dz_dy, dem_resol, axis=0)
    d2z_dxdy = np.gradient(dz_dx, dem_resol, axis=0)
    
    # Calculate the plan curvature
    numerator = d2z_dx2 * dz_dy**2 + d2z_dy2 * dz_dx**2 - 2 * dz_dx * dz_dy * d2z_dxdy
    denominator = (dz_dx**2 + dz_dy**2)**1.5
    plan_curvature = numerator / denominator
    
    return plan_curvature


def slope_terms(slope):
    """Return RUSLE steepness and length exponent for a rise/run gradient."""
    slope = np.asarray(slope, dtype=float)
    if np.any(slope < 0):
        raise ValueError("Slope must be a non-negative rise/run ratio.")
    sine = np.sin(np.arctan(slope))
    S = np.where(slope < .09, 10.8 * sine + .03, 16.8 * sine - .50)
    beta = (sine / .0896) / (.56 + 3 * sine**.8)
    return S, beta / (1 + beta)


def ls_factor(slope, flow_acc, cell_size):
    """Incremental L, S and LS for square cells with one-cell contour width.

    Accumulation includes the current cell. Fractional counts are allowed.
    Missing terrain or accumulation propagates to all three outputs.
    """
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("Use a positive cell size in metres.")
    slope, count = np.broadcast_arrays(np.asarray(slope, float), np.asarray(flow_acc, float))
    if np.any(count < 1):
        raise ValueError("Accumulation must include the current cell.")
    valid = np.isfinite(slope) & np.isfinite(count)
    S, m = slope_terms(slope)
    outlet = count * cell_size
    inlet = (count - 1) * cell_size
    L = (outlet**(1+m) - inlet**(1+m)) / (cell_size * 22.13**m)
    L, S = np.where(valid, L, np.nan), np.where(valid, S, np.nan)
    return L, S, L * S


def calculate_aspect(dem, cell_size):
    """Calculate aspect (radians) from DEM."""
    dzdx = sobel(dem, axis=1) / (8 * cell_size)
    dzdy = sobel(dem, axis=0) / (8 * cell_size)
    
    aspect = np.arctan2(dzdy, -dzdx)
    
    return aspect

def ls_factor2(slope, aspect, flow_acc, cell_size):
    """
    Compute the LS-factor for soil erosion modeling using the Desmet and Govers (1996) method.

    Parameters:
    -----------
    slope : 2D array-like
        Slope values expressed as rise/run (not degrees or radians).
        Example: np.tan(slope_angle_in_degrees)

    aspect : 2D array-like
        Aspect in radians (0 = east, pi/2 = north, etc.), from DEM.

    flow_acc : 2D array-like
        Flow accumulation (number of upslope contributing cells).

    cell_size : float
        Size of the DEM raster cell in meters.

    Returns:
    --------
    L : 2D array-like
        Slope length factor (dimensionless)

    S : 2D array-like
        Slope steepness factor (dimensionless)

    LS : 2D array-like
        Combined LS factor (dimensionless)
    """

    # Convert slope to radians for use in trigonometric formulas
    slope_rad = np.arctan(slope)

    # --- S Factor (Slope Steepness) ---
    # RUSLE standard formulas based on slope in radians (Foster et al., 1981 / Renard et al., 1997)
    slope_percent = slope * 100
    S = np.where(
        slope_percent < 9,
        10.8 * np.sin(slope_rad) + 0.03,
        16.8 * np.sin(slope_rad) - 0.50
    )

    # --- m Exponent (Slope-dependent) ---
    # m controls the influence of slope on the L factor; depends on slope angle
    beta = (np.sin(slope_rad) / 0.0896) / (0.56 + 3 * (np.sin(slope_rad) ** 0.8))
    m = beta / (1 + beta)

    # --- L Factor (Slope Length) ---
    # A is upslope contributing area (m²)
    A = flow_acc * (cell_size ** 2)

    # Xi,j from Desmet & Govers: direction correction using aspect
    X = np.abs(np.sin(aspect) + np.cos(aspect))

    # Avoid divide-by-zero issues
    X[X == 0] = 1e-6
    m = np.clip(m, 0, 1)  # Limit m to [0, 1] for stability

    D = cell_size
    L = (((A + D**2)**(m + 1) - A**(m + 1)) / ((D**(m + 2)) * X)) * (1 / (22.13**m))

    # --- Mask for slopes steeper than 50% (≈ 26.6°)
    LS = L * S
    LS[slope > 0.5] = 0  # 0.5 = 50% slope = tan(26.6°)

    return L, S, LS
