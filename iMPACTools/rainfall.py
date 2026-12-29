"""
@author: Andres Peñuela
contact: apenuela@uco.es
"""

import numpy as np  # Import numpy for array operations if using numpy functions
import pandas as pd
from scipy.stats import gamma

def fill_rainfall_data(raw_rain_data):
    """
    Fill missing values in rainfall data using a monthly Gamma distribution model.

    Parameters:
    - raw_rain_data: pandas DataFrame with a DatetimeIndex and a 'rain' column

    Returns:
    - filled_rain_data: pandas DataFrame with missing 'rain' entries filled by synthetic values
    """
    # Prepare arrays for Gamma parameters for each month
    fit_alpha_rain, fit_loc_rain, fit_beta_rain = np.zeros([12,]), np.zeros([12,]), np.zeros([12,])
    # Remove NaNs for fitting
    fit_rain_data = pd.DataFrame.copy(raw_rain_data)
    fit_rain_data.dropna(subset=["rain"], inplace=True)
    # Fit Gamma distribution to each month
    for m in np.arange(12):
        month_rain = fit_rain_data[fit_rain_data.index.month == m + 1]["rain"]
        fit_alpha_rain[m], fit_loc_rain[m], fit_beta_rain[m] = gamma.fit(month_rain)
    # Generate synthetic rain data for all rows
    syn_rain_data = pd.DataFrame.copy(raw_rain_data)
    for i in np.arange(raw_rain_data.shape[0]):
        m = raw_rain_data.index[i].month
        syn_rain_data.iloc[i, syn_rain_data.columns.get_loc("rain")] = gamma.rvs(
            fit_alpha_rain[m-1], fit_loc_rain[m-1], fit_beta_rain[m-1]
        )
    # Fill missing values in rain data with synthetic values
    filled_rain_data = pd.DataFrame.copy(raw_rain_data)
    nan_mask = raw_rain_data['rain'].isna()
    filled_rain_data.loc[nan_mask, 'rain'] = syn_rain_data.loc[nan_mask, 'rain']
    return filled_rain_data

def net_rainfall(PI, rain, num_rain_days=None):
    """
    Calculate the net rainfall after losses and the mean daily rainfall.
    
    Parameters:
    - PI: float, plant interception (e.g., 0.1 for 10% interception)
    - rain: int, float, list, tuple or numpy array representing rainfall data
    - num_rain_days: int, optional, the number of days with rainfall data provided
    
    Returns:
    - total_rain: float, total net rainfall after losses
    - mean_daily_rain: float, average daily net rainfall over the rainy days
    """
    # Case 1: If rain is a single numeric value and the number of rain days is provided
    if isinstance(rain, (int, float)) and num_rain_days:
        rain_net = rain * (1 - PI)  # Apply the loss percentage to the rainfall
        total_rain = rain_net  # Total rain is just the net rain since it's a single value
        print(rain_net, total_rain, num_rain_days)  # Print intermediate values (can be removed)
        mean_daily_rain = total_rain / num_rain_days  # Calculate the mean daily rain
    # Case 2: If rain is a list, tuple, or numpy array
    elif isinstance(rain, (list, tuple, np.ndarray)):
        rain_net = np.array(rain) * (1 - PI)  # Apply the loss percentage to the rainfall
        num_rain_days = np.sum(rain_net > 1)  # Count days with significant rainfall (net > 1)
        total_rain = np.sum(rain_net)  # Sum of all net rainfall values
        mean_daily_rain = total_rain / num_rain_days  # Calculate mean daily rain
    else:
        raise ValueError("Unsupported type for 'rain'. Must be either int, float (and provide a value for num_rain_days), or list, tuple, numpy array.")
    return total_rain, mean_daily_rain

def rainfall_energy(total_rain, canopy_cover, rain_intensity, plant_height):
    """
    Estimate rainfall kinetic energy considering canopy cover and rain intensity.

    Parameters:
    - total_rain: float, total rainfall (mm)
    - canopy_cover: float, fraction of ground covered by canopy (0-1)
    - rain_intensity: float, rainfall intensity (mm/h)
    - plant_height: float, plant height (m)

    Returns:
    - rain_energy: float, total rainfall kinetic energy (unit depends on equation scaling)
    """
    # Direct throughfall
    DT = total_rain*(1 - canopy_cover)
    DT_energy = DT*(11.9+8.73*np.log10(rain_intensity))
    
    # Leaf drainage
    LD = total_rain*canopy_cover
    LD_energy = LD*(15.8 * plant_height - 5.87)
    
    rain_energy = DT_energy + LD_energy
    
    return rain_energy
      

def calculate_ei30(event_group, minutes=10):
    """EI30 for one complete storm, given rainfall depths in mm per interval."""
    from .erosivity import storm
    return storm(event_group["rain"], minutes)["EI30"]
