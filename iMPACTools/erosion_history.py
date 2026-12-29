"""Rainfall audit, historical RUSLE comparisons and exports for iMPACT-Test 5."""
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from .catchment_maps import save_maps, RUSLE_FILES
from .rusle_viewer import explore_cells

DAILY = "Daily_Rain_1996_2021.xlsx"
FILLED = "Daily_Rain_1996_2021_fill.xlsx"
CORDOBA = [("rain_15min_2016_2021_Cordoba.xlsx", 15),
           ("rain_10min_2022_2025_Cordoba.xlsx", 10)]


def choose_history(root):
    sites = []
    for site, names in [("Montefrio", [DAILY, FILLED]), ("SantaCruz", [f for f, _ in CORDOBA])]:
        folder = Path(root) / "Case_studies" / site
        if (all((folder / "climate" / f).is_file() for f in names)
                and all((folder / f).is_file() for f in RUSLE_FILES.values())):
            sites.append(site)
    if not sites:
        raise FileNotFoundError("Check rainfall workbooks and RUSLE inputs in Case_studies.")
    menu = widgets.Dropdown(description="Case study", options=sites)
    display(menu)
    return menu


def _read(path, date_format=None):
    data = pd.read_excel(path, usecols=[0, 1])
    dates = pd.to_datetime(data.iloc[:, 0], format=date_format)
    rain = pd.Series(pd.to_numeric(data.rain, errors="coerce").to_numpy(), index=dates).sort_index()
    if not rain.index.is_unique or rain.index.hasnans or (rain < -1e-8).any():
        raise ValueError(f"Check dates or negative rainfall in {path.name}.")
    return rain.clip(lower=0)


def _months(raw, minutes, source, filled=None):
    start, end = raw.index.min().year, raw.index.max().year
    expected = pd.date_range(f"{start}-01-01", f"{end+1}-01-01", freq=f"{minutes}min")[:-1]
    if not raw.index.isin(expected).all():
        raise ValueError("Rainfall timestamps are not aligned to the expected time step.")
    first_stamp, last_stamp = raw.index[0], raw.index[-1]
    raw = raw.reindex(expected)
    monthly = raw.resample("MS")
    table = pd.DataFrame({"expected": monthly.size(), "observed": monthly.count(),
                          "observed_mm": monthly.sum(min_count=1)})
    table["file"] = source
    table["minutes"] = minutes
    table["coverage"] = table.observed / table.expected
    if filled is not None:
        completed = raw.fillna(filled.reindex(expected))
        table["rain_mm"] = completed.resample("MS").sum()
        table.loc[completed.resample("MS").count() < table.expected, "rain_mm"] = np.nan
    else:
        table["rain_mm"] = table.observed_mm / table.coverage.replace(0, np.nan)
    table["full_span"] = (((table.index.year > start) | (first_stamp == expected[0]))
                          & ((table.index.year < end) | (last_stamp == expected[-1])))
    return table


def choose_daily_fill(root, case=None):
    """Offer Start 1 rainfall exports only for the matching daily series."""
    selector = widgets.Dropdown(description='Daily gaps',layout={'width':'85%'})
    def update(change=None):
        enabled = case is None or case.value == 'Montefrio'
        paths = sorted((root / 'iMPACT-Start' / 'results').glob(
            'Montefrio_Climate_*/' + FILLED), reverse=True) if enabled else []
        label = 'Supplied completed workbook' if enabled else 'Not used for subdaily records'
        selector.options = [(label,None)] + [(p.parent.name,p) for p in paths]
        selector.index = 0
        selector.disabled = not enabled
    update()
    if case is not None:
        case.observe(update,names='value')
    display(selector)
    return selector


def rainfall(folder, fill_path=None):
    folder = Path(folder)
    climate = folder / "climate"
    if folder.name == "Montefrio":
        raw = _read(climate / DAILY)
        gapfilled = _read(fill_path) if fill_path else _read(climate / FILLED, "%m/%d/%Y")
        monthly = _months(raw, 1440, DAILY, gapfilled)
    else:
        monthly = pd.concat([_months(_read(climate / f), minutes, f) for f, minutes in CORDOBA])
    if not monthly.index.is_unique:
        raise ValueError("Overlapping records need a single source per month.")
    years = monthly.groupby(monthly.index.year)
    audit = years[["expected", "observed"]].sum()
    audit["coverage"] = audit.observed / audit.expected
    audit["weakest_month"] = years.coverage.min()
    audit["complete"] = years.full_span.all() & (years.rain_mm.count() == 12)
    totals = monthly.rain_mm.groupby([monthly.index.year, monthly.index.month]).sum(min_count=1).unstack()
    return monthly, audit, totals


def audit_plot(audit):
    years = np.arange(audit.index.min(), audit.index.max()+1)
    plot = audit.reindex(years)
    fig, ax = plt.subplots(figsize=(10, 2.6), constrained_layout=True)
    colors = np.where(plot.complete.eq(True) & (plot.coverage >= .9), "#10786c", "#c65c21")
    ax.bar(years, plot.coverage*100, color=colors)
    ax.axhline(90, ls="--", color="#17374b")
    ax.set(ylim=(0, 105), ylabel="Observed slots (%)", xticks=years, title="Original rainfall coverage")
    ax.tick_params(axis="x", labelrotation=60)
    plt.show()


def history_lab(annual, maps, site, simulate):
    y0, y1 = int(annual.index.min()), int(annual.index.max())
    def slider(**kwargs):
        return widgets.IntSlider(continuous_update=False, **kwargs)
    period = widgets.IntRangeSlider(description="Period", min=y0, max=y1, value=(y0, y1),
                                    continuous_update=False, layout={"width": "450px"})
    coverage = slider(description="Min. data %", min=0, max=100, value=90)
    change = slider(description="Start cover", min=y0, max=y1, value=(y0+y1)//2)
    cut = slider(description="C cut (%)", min=0, max=100, value=50, step=5)
    year = widgets.Dropdown(description="Inspect")
    layer = widgets.ToggleButtons(options=["Selected year", "Mean", "Cumulative", "Avoided"])
    result = {}
    out = widgets.Output()
    busy = [False]

    @out.capture(clear_output=True, wait=True)
    def refresh(change_event=None):
        if busy[0]:
            return
        busy[0] = True
        try:
            result.clear()
            first, last = period.value
            subset = annual.loc[first:last]
            keep = subset.complete & (100*subset.coverage >= coverage.value)
            retained = subset.loc[keep].copy()
            years = [int(y) for y in retained.index]
            previous = year.value
            if list(year.options) != years:
                year.options = years
                if years:
                    year.value = previous if previous in years else years[0]
            if not years:
                print("No eligible years. Widen the period or lower the coverage threshold.")
                return
            table, layers = simulate(retained, change.value, cut.value, year.value)
            print(f"{site} | {len(table)} of {last-first+1} calendar years used | "
                  f"Excluded: {sorted(set(range(first, last+1))-set(years)) or 'none'}")
            print(f"Inspecting {year.value} | C = {table.loc[year.value, 'C']:.3f} | "
                  f"Rain: {table.loc[year.value, 'rain_mm']:.1f} mm | "
                  f"Observed: {table.loc[year.value, 'coverage']:.1%}")
            plot_history(table, layers, first, last, year.value, change.value, layer.value)
            total = table.scenario.sum()
            print(f"Scenario mean: {table.scenario.mean():.2f} t/ha/yr | Sum: {total:.1f} t/ha | "
                  f"Avoided over {maps.area:.2f} ha: {(table.baseline.sum()-total)*maps.area:,.0f} t")
            peak = table.scenario.idxmax()
            if total > 0:
                print(f"Largest modelled loss: {peak} ({table.loc[peak, 'scenario']/total:.1%} of the sum)")
            result.update(table=table, layers=layers, settings=dict(site=site, first=first, last=last,
                          min_coverage_pct=coverage.value, change_year=change.value, cut_pct=cut.value,
                          selected_year=year.value, used_years=len(table)))
        finally:
            busy[0] = False

    for control in (period, coverage, change, cut, year, layer):
        control.observe(refresh, names="value")
    display(widgets.VBox([period, widgets.HBox([coverage, year]), widgets.HBox([change, cut]), layer, out]))
    refresh()
    return result


def plot_history(table, layers, first, last, year, change, view):
    fig = plt.figure(figsize=(11, 5.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1])
    rain = fig.add_subplot(grid[0, 0])
    loss = fig.add_subplot(grid[1, 0], sharex=rain)
    spatial = fig.add_subplot(grid[:, 1])
    rain.bar(table.index, table.rain_mm, color="#53839a")
    rain.set_ylabel("Rain (mm)")
    rain.set_title("Grey gaps are excluded years")
    loss.bar(table.index, table.baseline, color="#d29463", label="Fixed C")
    loss.bar(table.index, table.scenario, width=.52, color="#116c65", label="Cover scenario")
    loss.set_ylabel("Loss (t/ha/yr)")
    loss.legend(fontsize=8)
    for ax in (rain, loss):
        for gap in set(range(first, last+1)) - set(table.index):
            ax.axvspan(gap-.5, gap+.5, color="#e2e6e9", zorder=0)
        ax.axvspan(year-.45, year+.45, facecolor="none", edgecolor="#522780", linewidth=2)
        if first <= change <= last:
            ax.axvline(change-.5, color="#293b49", ls="--")
        ax.set_xlim(first-.6, last+.6)
        ax.set_xticks(np.arange(first, last+1, max(1, (last-first+1)//6)))
    values = layers[view]
    annual = view in ("Mean", "Selected year")
    vmax = np.nanpercentile(layers["Baseline peak"] if annual else layers["Baseline sum"], 98)
    image = spatial.imshow(values, cmap="YlOrRd", vmin=0, vmax=max(vmax, 1e-12))
    spatial.set_title(str(year) if view == "Selected year" else view + " · retained years")
    spatial.set_axis_off()
    fig.colorbar(image, ax=spatial, orientation="horizontal", shrink=.9, pad=.03,
                 label="t/ha/yr" if annual else "t/ha", extend="max")
    plt.show()


def inspect_year(result, maps, practice):
    if not result:
        print("Select a period with eligible years first.")
        return
    settings = result["settings"]
    year = settings["selected_year"]
    row = result["table"].loc[year]
    explore_cells(f"{settings['site']} · {year}", maps.K, maps.LS, result["layers"]["Selected year"],
                  float(row.R_proxy), float(row.C), float(practice), float(maps.cell_ha))


def save_history(destination, result, monthly, annual, maps, params):
    if not result:
        print("No eligible years to export.")
        return
    settings = dict(result["settings"], **params)
    layers = result["layers"]
    save_maps(destination, maps.grid, {"selected_year": layers["Selected year"], "mean": layers["Mean"]},
              settings, "t/ha/yr")
    save_maps(destination / "totals", maps.grid, {"cumulative": layers["Cumulative"],
              "avoided": layers["Avoided"]}, settings, "t/ha")
    result["table"].to_csv(destination / "annual_loss.csv", index_label="year")
    monthly.to_csv(destination / "rainfall_audit.csv", index_label="month")
    annual.to_csv(destination / "annual_climate.csv", index_label="year")
