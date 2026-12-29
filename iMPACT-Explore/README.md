# iMPACT-Explore

Start with a synthetic catchment where the terrain is under your control. Then explore how rainfall and land management could change an orchard decision.

**All ten lessons are available.** Follow the sequence or open a lesson directly from the table.

| Lesson | Question and experiment | Builds on |
|---|---|---|
| [1. Building a synthetic catchment](1.Building_a_synthetic_catchment.ipynb) | **Can two landscapes drain the same area and still have different erosion risks?** Generate a valley, move a gauge upstream and follow the largest tributary. Double the relief, compare LS on the same hillslopes and calculate the cover factor needed to restore mean soil loss. | Start 4 and 8 · Test 10 |
| [2. A baseline for scenario comparisons](2.A_baseline_for_scenario_comparisons.ipynb) | **What should stay fixed when you compare futures?** Rebuild a reference run for Montefrío or Santa Cruz. Check factor sources, units, spatial coverage and the difference between annual rates and total mass. | Start 10 · Test 6 |
| [3. Rainfall scenarios and storm intensity](3.Rainfall_scenarios_and_storm_intensity.ipynb) | **What if annual rainfall stays the same but storms become more intense?** Redistribute rainfall within and between storms. Compare event erosivity, annual R and the information lost when only monthly totals remain. | Start 6 · Test 5 |
| [4. Bias correction of rainfall scenarios](4.Bias_correction_of_rainfall_scenarios.ipynb) | **Does correcting mean rainfall also correct extreme events?** Fit a correction on a reference period, hold out other years and evaluate wet-day frequency, upper quantiles and erosivity separately. | Explore 3 · Test 6 |
| [5. Changing climate and soil loss](5.Changing_climate_and_soil_loss.ipynb) | **Which changes in rainfall matter most for the orchard?** Apply alternative erosivity scenarios to the same hillslopes. Compare seasonal exposure, annual losses and threshold exceedance across scenarios. | Explore 2–4 · Test 7 |
| [6. Land use and cover transitions](6.Land_use_and_cover_transitions.ipynb) | **What happens if ground cover changes in only part of the catchment?** Assign alternative management calendars to selected areas. Compare the effects of timing, location and extent on the C factor and soil loss. | Start 9 · Explore 2 |
| [7. Combined climate and land use impacts](7.Combined_climate_and_land_use_impacts.ipynb) | **Can better cover offset a shift in rainfall erosivity?** Cross climate and management scenarios. Separate their individual and combined effects on a common footprint and locate new hotspots. | Explore 5 and 6 |
| [8. Comparing mitigation strategies](8.Comparing_mitigation_strategies.ipynb) | **How much soil could you protect with a fixed budget?** Compare cover, support practices and targeted interventions. Track avoided loss, treated area and cost under explicit assumptions. | Start 10 · Explore 7 |
| [9. Sensitivity across seasons and scenarios](9.Sensitivity_across_seasons_and_scenarios.ipynb) | **Does the most influential factor change through time?** Extend the PAWN analysis in SAFE Toolbox across seasons and management scenarios. Check whether rankings survive changes in sample size and input ranges. | Test 8 · Explore 7 |
| [10. Robust decisions under uncertainty](10.Robust_decisions_under_uncertainty.ipynb) | **Which intervention would you choose before knowing the future?** Compare strategies across plausible futures. Examine target attainment, worst outcomes and regret, then defend a recommendation and identify a monitoring priority. | Test 10 · Explore 8 and 9 |

## Comparing scenarios

[Explore 2](2.A_baseline_for_scenario_comparisons.ipynb) accepts supplied orchard inputs, a saved Start 10 baseline or an Explore 1 synthetic export. It compares soil loss over shared cells and records the area excluded from each comparison. Save the reference before introducing a new rainfall scenario.

Explore 3 reads the Montefrío teaching record from Start 6. Use a saved Montefrío baseline from Explore 2 or the supplied example. The optional export includes paired ten-minute series, storm diagnostics, monthly and annual totals and the settings used to scale gross soil loss.

Explore 4 accepts an Explore 3 export or rebuilds a paired example. Fit mean scaling and empirical quantile mapping to 2020–22, then test their effects on storms and scenario changes in 2023–24. The experiment adds simulated model errors to both ten-minute series.

Explore 5 combines a Montefrío baseline from Explore 2, ten-minute series from Explore 3 or 4 and a relative cover calendar from Start 9. Defaults are provided for all three inputs. Keep annual erosivity fixed to isolate timing, then compare gross loss and hectares above a chosen threshold across rainfall methods.

Explore 6 accepts a Montefrío export from Explore 5 or Explore 2 and runs with supplied inputs. Compare equal-area interventions under historical erosivity. Save the selected cells, C map, loss maps and both monthly climates for Explore 7.

Explore 7 accepts an Explore 6 transition, an Explore 5 climate run or the supplied example. Keep the treatment area fixed, separate the climate and land use effects and check where new hotspots appear. Save the four cases and the interaction for the mitigation comparison.

Explore 8 uses the climate-only map from Explore 7 or rebuilds the supplied example. Compare seasonal cover, contour strips and both measures under a fixed annual budget. Test the effect of placement and prices, then export the three alternatives for Explore 10.

Explore 9 uses SAFE PAWN from Test 8. Bring your fixed treatments from Explore 8, start from Explore 7 weather or rebuild the supplied example. The export pairs inputs and seasonal losses across plans by draw number for Explore 10.

Explore 10 joins Explore 9 draws with the original Explore 8 costs. Compare affordable plans by target attainment, mean loss, worst loss and maximum regret. Save your advice and identify a measurement that could change the decision.

## Working with the synthetic landscape

Run cells from the top in the project environment. After changing the landscape controls, rerun from the area check before exporting. The optional export contains six rasters, a branch profile and settings in a new results folder. The metre grid has a local origin. It does not represent a location in either orchard.

The original terrain and sensitivity prototypes remain separate from this numbered sequence. The seasonal sensitivity lesson builds on [Test 8](../iMPACT-Test/8.Global_sensitivity_analysis.ipynb).

[All notebooks](../NOTEBOOKS.md)
