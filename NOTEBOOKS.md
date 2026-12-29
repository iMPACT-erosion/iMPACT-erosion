# iMPACT notebook guide

Open a lesson in Jupyter with the project environment. Run cells from the top. Each lesson includes a short self-check. To compare sites, change the selector and rerun the cells below it. Use a fresh kernel when switching lessons.

**For a first visit**, open [the RUSLE challenge](iMPACT-Start/10.Soil_erosion_modelling_RUSLE.ipynb) with the supplied inputs. To build your own baseline, work through Start 6–9, save the runs and reopen the selectors in Start 10.

**For field work**, use Test 1 to plan locations and Test 2 to inspect the effect of interpolation. Keep synthetic practice data separate from measured soil properties.

## iMPACT-Start

| Lesson | Experiment | Result |
|---|---|---|
| [1. Fill climate gaps](iMPACT-Start/1.Fill_climate_data_gaps.ipynb) | Compare wet-day frequency and rainfall totals across seeds. | Daily Montefrio series → Start 6 and Test 5 |
| [2. Fill sinks](iMPACT-Start/2.Fill_sinks.ipynb) | Estimate the volume needed to drain a depression. | Filled terrain → Start 3 or 4 |
| [3. Flow accumulation](iMPACT-Start/3.Flow_accumulation.ipynb) | Compare D8 and multiple-flow pathways. | Terrain and routing tables → Start 4 uses the terrain |
| [4. Catchment delineation](iMPACT-Start/4.Catchment_delineation.ipynb) | Move the outlet and check the contributing area. | Catchment, masks and routing tables |
| [5. Tillage erosion](iMPACT-Start/5.Tillage_erosion.ipynb) | Balance erosion and deposition on a closed field. | Signed redistribution maps |
| [6. Rainfall erosivity](iMPACT-Start/6.Rainfall_erosivity.ipynb) | Find the wettest half hour and screen incomplete years. | Annual erosivity from usable years → Start 10 |
| [7. Soil erodibility](iMPACT-Start/7.Soil_erodibility.ipynb) | Compare samples and examine missing laboratory measurements. | K estimates → Test 2 or Start 10 |
| [8. Topographic factor](iMPACT-Start/8.Topographic_factor.ipynb) | Test slope length, gradient and routing separately. | LS grid → Start 9 and 10 |
| [9. Cover and support practices](iMPACT-Start/9.Land_Cover_and_Practices_factors.ipynb) | Find the most effective four months of extra cover. | C and P scenario → Start 10 |
| [10. RUSLE](iMPACT-Start/10.Soil_erosion_modelling_RUSLE.ipynb) | Compare four strategies for a fixed treatment budget. | Loss maps, treated cells and comparison on common terrain |

## iMPACT-Test

| Lesson | Experiment | Result |
|---|---|---|
| [1. Soil sampling](iMPACT-Test/1.Optimized_soil_sampling.ipynb) | Compare four designs with the same sample budget. | Field workbook → Test 2 |
| [2. Spatial interpolation](iMPACT-Test/2.Spatial_interpolation.ipynb) | Compare five methods and hold one point out. | Interpolated K maps → Start 10 |
| [3. Interpolation uncertainty](iMPACT-Test/3.Spatial_interpolation_uncertainty.ipynb) | Change the samples and the IDW power independently. | Spread maps and point errors |
| [4. Observed soil erosion](iMPACT-Test/4.Understanding_observed_soil_erosion.ipynb) | Check signs, spatial relationships and residual patterns. | Point diagnostics |
| [5. Soil erosion history](iMPACT-Test/5.Reconstructing_soil_erosion_history.ipynb) | Test an earlier start for conservation practices. | Annual estimates and cumulative scenarios |
| [6. Model performance](iMPACT-Test/6.Model_performance_evaluation.ipynb) | Compare average error, missed sites and extra visits. | Performance and screening results |
| [7. Monte Carlo simulations](iMPACT-Test/7.Monte_Carlo_simulations.ipynb) | Estimate exceedance probabilities and simulation error. | Simulated losses and risk map |
| [8. Global sensitivity](iMPACT-Test/8.Global_sensitivity_analysis.ipynb) | Compare PAWN rankings with a dummy input and several seeds. | Sensitivity estimates from SAFE |
| [9. Model calibration](iMPACT-Test/9.Model_calibration.ipynb) | Fit C manually and automatically on western sites. | Calibration and split → Test 10 |
| [10. Validation and predictive uncertainty](iMPACT-Test/10.Model_validation_and_predictive_uncertainty.ipynb) | Test the eastern predictions and spatial folds. | Coverage, interval widths and out-of-fold errors |

## iMPACT-Explore

[1. Building a synthetic catchment](iMPACT-Explore/1.Building_a_synthetic_catchment.ipynb) · Move the outlet and double the relief. Compare drainage area and hillslope erosion.

[2. A baseline for scenario comparisons](iMPACT-Explore/2.A_baseline_for_scenario_comparisons.ipynb) · Check the reference and distinguish changing map coverage from erosion change.

[3. Rainfall scenarios and storm intensity](iMPACT-Explore/3.Rainfall_scenarios_and_storm_intensity.ipynb) · Move rainfall within and between storms while keeping every monthly total fixed. Test the effect on erosivity and orchard soil loss.

[4. Bias correction of rainfall scenarios](iMPACT-Explore/4.Bias_correction_of_rainfall_scenarios.ipynb) · Fit two daily corrections, test unseen storms and check how much of the change in erosivity survives.

[5. Changing climate and soil loss](iMPACT-Explore/5.Changing_climate_and_soil_loss.ipynb) · Shift monthly erosivity against a fixed cover calendar and map threshold crossings on the same hillslopes.

[6. Land use and cover transitions](iMPACT-Explore/6.Land_use_and_cover_transitions.ipynb) · Allocate the same area in three locations, change the cover calendar and check whether you can reduce gross loss by 20%.

[7. Combined climate and land use impacts](iMPACT-Explore/7.Combined_climate_and_land_use_impacts.ipynb) · Cross two climates with two land use plans, quantify their interaction and locate new erosion hotspots.

[8. Comparing mitigation strategies](iMPACT-Explore/8.Comparing_mitigation_strategies.ipynb) · Allocate an annual budget across one of three packages, compare avoided loss and find the minimum spending needed to restore historical loss.

[9. Sensitivity across seasons and scenarios](iMPACT-Explore/9.Sensitivity_across_seasons_and_scenarios.ipynb) · Use SAFE PAWN to compare seasonal and annual loss with the tonnes avoided by each plan. Test the rankings across ranges, seeds and sample sizes.

[10. Robust decisions under uncertainty](iMPACT-Explore/10.Robust_decisions_under_uncertainty.ipynb) · Defend an affordable plan across paired futures, compare worst outcomes and regret, and choose a monitoring priority.

[View all ten Explore lessons](iMPACT-Explore/README.md)

## Comparing results

- Save buttons create separate run folders under the relevant section’s **results** directory. Keep the summary with its maps. A fresh session may have no previous exports.
- Start 1 uses the Montefrio daily records. The other site has subdaily data. In Start 6, the monthly proxy exercise uses Montefrio even when a Córdoba storm series is selected.
- Changing the outlet in Start 4 does not move measured sample locations. Later lessons retain the supplied catchment boundary so the sample data and layers still match.
- Compare erosion totals on the same cells. A missing pixel is not a prediction of zero. The signed tillage maps in Start 5 describe a separate process from sheet and rill erosion.
