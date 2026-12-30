"""Unit tests for core scientific invariants in iMPACTools."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from iMPACTools import (
    catchment_maps,
    dem_analysis,
    ensemble_validation,
    equifinality,
    joint_monte_carlo,
    lhs,
    robust_decisions,
    sediment_budget,
    structural,
    tillage_erosion,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_budget_data(gross, capacity_grad=0.1, cell_ha=0.01):
    """Build a minimal 2x2 single-outlet downhill D8 network."""
    # Cells: (0,0)=0 -> (0,1)=1 -> (1,1)=3 (outlet); (1,0)=2 -> (1,1)=3
    inside = np.ones((2, 2), dtype=bool)
    hills = np.array([[True, True], [True, False]])
    active = hills & np.isfinite(gross)
    u = np.array([0, 2, 1])
    v = np.array([1, 3, 3])
    area = np.array([[1.0, 2.0], [1.0, 4.0]]) * cell_ha
    gradient = np.array([[capacity_grad, capacity_grad], [capacity_grad, 0.0]])
    return SimpleNamespace(
        inside=inside,
        hills=hills,
        active=active,
        gross=np.where(active, gross, np.nan),
        ha=cell_ha,
        area=area,
        gradient=gradient,
        u=u,
        v=v,
        outlet=3,
    )


class TestTillageRedistribution:
    def test_closed_field_conserves_mass_with_nans(self):
        dem = np.array(
            [
                [10.0, 12.0, 11.0, np.nan],
                [9.0, 15.0, 10.0, 8.0],
                [np.nan, 11.0, 9.5, 7.0],
            ]
        )
        result = tillage_erosion.redistribution(dem, dx=5.0, k=0.4, direction="Both axes")
        assert np.array_equal(np.isnan(result), np.isnan(dem))
        assert np.isclose(np.nansum(result), 0.0, atol=1e-12)

    @pytest.mark.parametrize("direction", ["Both axes", "East-west", "North-south"])
    def test_zero_coefficient_gives_zero(self, direction):
        dem = np.array([[1.0, 2.0], [3.0, 5.0]])
        result = tillage_erosion.redistribution(dem, dx=2.0, k=0.0, direction=direction)
        assert np.all(result == 0.0)

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            tillage_erosion.redistribution(np.array([1.0, 2.0]), dx=5.0, k=0.1)
        with pytest.raises(ValueError):
            tillage_erosion.redistribution(np.full((2, 2), np.nan), dx=5.0, k=0.1)
        with pytest.raises(ValueError):
            tillage_erosion.redistribution(np.ones((2, 2)), dx=0.0, k=0.1)
        with pytest.raises(ValueError):
            tillage_erosion.redistribution(np.ones((2, 2)), dx=5.0, k=-0.1)


class TestTopographyAndStructure:
    def test_slope_terms_rejects_negative_gradient(self):
        with pytest.raises(ValueError):
            dem_analysis.slope_terms(np.array([-0.01, 0.1]))

    def test_ls_factor_validates_and_propagates_nan(self):
        slope = np.array([[0.05, 0.2], [np.nan, 0.1]])
        acc = np.array([[1.0, 4.0], [2.0, np.nan]])
        L, S, LS = dem_analysis.ls_factor(slope, acc, cell_size=5.0)
        assert np.allclose(L * S, LS, equal_nan=True)
        assert np.isnan(LS[1, 0]) and np.isnan(LS[1, 1])
        assert np.isfinite(LS[0, 0]) and np.isfinite(LS[0, 1])

        with pytest.raises(ValueError):
            dem_analysis.ls_factor(0.1, 0.5, cell_size=5.0)
        with pytest.raises(ValueError):
            dem_analysis.ls_factor(0.1, 1.0, cell_size=0.0)

    def test_quadratic_s_monotonic_and_non_negative_only(self):
        s = structural.quadratic_s(np.array([0.0, 0.09, 0.3]))
        assert np.all(np.diff(s) > 0)
        with pytest.raises(ValueError):
            structural.quadratic_s(np.array([-0.1]))

    def test_priority_comparison_ignores_nan_and_matches_identical_maps(self):
        first = np.array([[10.0, 5.0], [1.0, np.nan]])
        zones, n, totals, avoided = structural.priority_comparison(first, first, percent=34)
        assert n == 1
        assert np.isnan(zones[1, 1])
        assert zones[0, 0] == 3
        assert np.allclose(totals, [16.0, 16.0])
        assert np.allclose(avoided, 5.0)


class TestSedimentBudget:
    def test_balance_closure_and_retention(self):
        gross = np.array([[20.0, 30.0], [10.0, np.nan]])
        data = _make_budget_data(gross)
        run = sediment_budget.route(data, capacity=10.0, retention=25)
        s = run.summary
        assert np.isclose(s["gross"], s["deposition"] + s["channel_storage"] + s["yield_t_yr"])
        assert np.isclose(s["balance_error"], 0.0, atol=1e-12)
        assert 0.0 <= s["SDR"] <= 1.0
        assert np.isclose(s["channel_storage"], 0.25 * (s["yield_t_yr"] + s["channel_storage"]))

    def test_capacity_extremes(self):
        gross = np.array([[20.0, 30.0], [10.0, np.nan]])
        data = _make_budget_data(gross)
        trapped = sediment_budget.route(data, capacity=0.0, retention=0)
        assert np.isclose(trapped.summary["yield_t_yr"], 0.0)
        assert np.isclose(trapped.summary["deposition"], trapped.summary["gross"])

        unrestricted = sediment_budget.route(data, capacity=1e6, retention=0)
        assert np.isclose(unrestricted.summary["deposition"], 0.0)
        assert np.isclose(unrestricted.summary["yield_t_yr"], unrestricted.summary["gross"])

    def test_invalid_arguments_raise(self):
        data = _make_budget_data(np.array([[10.0, 10.0], [10.0, np.nan]]))
        with pytest.raises(ValueError):
            sediment_budget.route(data, capacity=-1.0, retention=0)
        with pytest.raises(ValueError):
            sediment_budget.route(data, capacity=10.0, retention=101)


class TestUncertaintyValidationAndDecisions:
    def test_variance_parts_closure_and_decomposition(self):
        # Pure model effect (constant across draws)
        y_model = np.repeat(np.array([[1.0], [3.0]]), 5, axis=1)
        m, p, inter = joint_monte_carlo.variance_parts(y_model)
        assert np.isclose(m, y_model.var())
        assert np.isclose(p, 0.0) and np.isclose(inter, 0.0)

        # Pure parameter effect (constant across models)
        y_param = np.repeat(np.array([[1.0, 2.0, 3.0, 4.0]]), 4, axis=0)
        m, p, inter = joint_monte_carlo.variance_parts(y_param)
        assert np.isclose(p, y_param.var())
        assert np.isclose(m, 0.0) and np.isclose(inter, 0.0)

        # Mixed interaction grid
        rng = np.random.default_rng(0)
        y = rng.normal(10.0, 2.0, size=(8, 100))
        parts = joint_monte_carlo.variance_parts(y)
        assert np.isclose(parts.sum(), y.var())

    def test_ensemble_validation_bounded_fit(self):
        x = np.array([[10.0, 20.0, 30.0], [10.0, 20.0, 30.0], [10.0, 20.0, 30.0]])
        y = np.array([3.5, 7.0, 10.5])  # exact slope 0.35
        coeffs = ensemble_validation.fit(
            x,
            np.array([y, -5.0 * np.ones(3), 50.0 * np.ones(3)]),
        )
        assert np.allclose(coeffs, [0.35, 0.0, 1.0])

    def test_equifinality_accepted_tolerance(self):
        table = pd.DataFrame({"RMSE_fit": [1.0, 1.04, 1.06]}, index=["M1", "M2", "M3"])
        limit, keep = equifinality.accepted(table, tolerance=5)
        assert np.isclose(limit, 1.05)
        assert keep.tolist() == [True, True, False]

    def test_robust_decisions_leaders_min_and_max(self):
        report = pd.DataFrame(
            {
                "Mean loss": [10.0, 8.0, 8.0],
                "Max regret": [4.0, 1.0, 3.0],
                "Target met (%)": [50.0, 80.0, 80.0],
            },
            index=["Untreated", "Cover", "Both"],
        )
        assert robust_decisions.leaders(report, "Mean loss") == ["Cover", "Both"]
        assert robust_decisions.leaders(report, "Max regret") == ["Cover"]
        assert robust_decisions.leaders(report, "Target met (%)") == ["Cover", "Both"]


class TestSpatialHelpersAndLhsShim:
    def test_cell_area_ha_metric_and_rejects_geographic(self):
        grid = {"crs": CRS.from_epsg(32630), "transform": from_origin(0, 0, 5, 5)}
        assert np.isclose(catchment_maps.cell_area_ha(grid), 0.0025)

        geo_grid = {"crs": CRS.from_epsg(4326), "transform": from_origin(0, 0, 0.01, 0.01)}
        with pytest.raises(ValueError):
            catchment_maps.cell_area_ha(geo_grid)

    def test_lhs_helpers_and_legacy_shim(self):
        Z = np.ones((4, 3), dtype=int)
        assert lhs.objective_function(Z) == 0
        pct = lhs.compute_percentiles(np.array([10.0, 0.0, 20.0]), np.array([0.0, 50.0, 100.0]))
        assert np.allclose(pct, [0.0, 10.0, 20.0])

        shim_path = ROOT / "iMPACT-Test" / "tools" / "lhs.py"
        spec = importlib.util.spec_from_file_location("legacy_tools_lhs", shim_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.compute_percentiles is lhs.compute_percentiles
        assert mod.objective_function is lhs.objective_function
