"""Start 9 · Calendar and orchard calculations shared by the four lesson steps."""
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from iMPACTools.management import MONTHS, PRACTICES, save_management


@dataclass(frozen=True)
class Plan:
    base: float = .20
    canopy: int = 0
    ground: int = 75
    start: int = 11
    duration: int = 4
    practice: str = "Up and down slope"
    grade: float = 10.
    custom: float = .7

    @property
    def p(self):
        if self.practice == "Contouring":
            return float(np.interp(self.grade, [1, 2, 7, 12, 18, 24], [.6, .6, .5, .6, .7, .8]))
        if self.practice == "Custom P":
            return self.custom
        return PRACTICES[self.practice]

    def calendar(self, weights):
        selected = (np.arange(1, 13) - self.start) % 12 < self.duration
        treated = self.base * (1 - .5*self.canopy/100) * (1 - .9*self.ground/100)
        ratios = np.where(selected, treated, self.base)
        return pd.DataFrame(dict(weight=weights, protected=selected, ratio=ratios,
                                 contribution=weights * ratios), index=MONTHS)


def seasonal_weights(events):
    by_year = events.groupby([events.start.dt.year.rename("year"),
                              events.start.dt.month.rename("month")]).EI30.sum().unstack(fill_value=0)
    by_year = by_year.reindex(columns=range(1, 13), fill_value=0)
    totals = by_year.sum(axis=0)
    return (totals / totals.sum()).to_numpy(), by_year.div(by_year.sum(axis=1), axis=0)


def windows(weights, duration):
    return np.array([np.roll(weights, -i)[:duration].sum() for i in range(12)])


def months_bar(calendar):
    fig = go.Figure(go.Bar(
        x=MONTHS, y=100*calendar.weight, customdata=calendar.ratio,
        marker_color=np.where(calendar.protected, "#219686", "#d9a565").tolist(),
        hovertemplate="%{x} · %{y:.1f}% of erosivity<br>Soil loss ratio %{customdata:.3f}<extra></extra>"))
    fig.update_xaxes(tickmode="array", tickvals=MONTHS, tickangle=-55)
    fig.update_yaxes(title_text="Erosivity share (%)", rangemode="tozero")
    return fig.update_layout(height=265, margin=dict(t=10, l=55, r=10, b=52))


def remaining_chart(plan, c):
    values = np.array([1., c/plan.base, plan.p, c*plan.p/plan.base])*100
    fig = go.Figure(go.Bar(x=values, y=["Initial","Cover only","Practice only","Both"],
                           orientation="h", text=[f"{v:.1f}%" for v in values],
                           textposition="outside", marker_color=["#b2946a","#219686","#447fb3","#ba632d"],
                           hovertemplate="%{y} · %{x:.1f}% remaining<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 140], visible=False)
    return fig.update_layout(height=210, margin=dict(t=4,l=96,r=6,b=4))


def orchard_result(site, maps, source, plan, calendar):
    c = calendar.contribution.sum()
    potential = 700. * maps.K * maps.LS
    before, after = potential*plan.base, potential*c*plan.p
    record = dict(site=site, LS_source=source, R=700., C=c, P=plan.p, area_ha=maps.area,
                  weights_source="Montefrio example 2020-2024", **asdict(plan),
                  initial_t_yr=np.nansum(before)*maps.cell_ha,
                  managed_t_yr=np.nansum(after)*maps.cell_ha)
    return record, before, after


def archive(grid, calendar, record, before, after):
    folder = f"{record['site']}_CP_Streamlit_{record['start']:02d}_{record['duration']}m"
    buf = BytesIO()
    with TemporaryDirectory() as work, ZipFile(buf, "w", ZIP_DEFLATED) as z:
        dest = Path(work) / folder
        save_management(dest, grid, calendar, record, before, after)
        for file in dest.iterdir():
            z.write(file, f"{folder}/{file.name}")
    return folder + ".zip", buf.getvalue()


def sketch():
    rain = "".join(f'<path d="M{x} {y} l-5 12" stroke="#337cb3" stroke-width="3"/>'
                   for x in range(30, 430, 27) for y in (22, 46))
    stems = "".join(f'<path d="M{x} {78+(x-20)*.34:.1f} q-10 -10 -10 -22 m10 22 q2 -17 12 -23" '
                    'stroke="#158264" stroke-width="4" fill="none"/>' for x in range(37,194,17))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 450 226">
    <rect width="450" height="226" rx="14" fill="#eff7f5"/>
    {rain}<path d="M20 78L204 141V164H20Z M247 78L430 141V164H247Z" fill="#cca067"/>
    {stems}<path d="M20 78L204 141" stroke="#146c56" stroke-width="5"/>
    <path d="M247 78L430 141" stroke="#84512e" stroke-width="4"/>
    <g stroke="#14745c" stroke-width="7" stroke-linecap="round">
    <path d="M285 91h28M337 109h28M387 126h28"/></g>
    <g font-family="sans-serif" font-size="17" font-weight="600" fill="#163e46" text-anchor="middle">
    <text x="112" y="195">C · Ground cover</text><text x="339" y="195">P · Contour strips</text>
    </g></svg>"""
