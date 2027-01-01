"""Start 6. Keep the synthetic storm, gauge record and monthly proxy independent."""
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from iMPACTools.erosivity import catalogue, paired_energy, storm
from iMPACTools.erosion_history import rainfall


def design(share):
    p = np.full(12, 24 * (1 - share / 100) / 9)
    p[3:6] = 24 * share / 300
    return p, storm(p, 10)


def analyse(rain, step):
    events = catalogue(rain, step)
    if events.empty:
        events = events.astype({"start": "datetime64[ns]", "bounded": bool,
                                "eligible": bool, "EI30": float, "I30": float})
    events = paired_energy(rain, step, events)
    retained = events.loc[events.bounded & events.eligible]
    grouped = rain.groupby(rain.index.year)
    years = pd.DataFrame(dict(expected=grouped.size(), observed=grouped.count(),
                              rain_mm=grouped.sum(min_count=1)))
    years.index.name = "year"
    years["coverage_pct"] = 100 * years.observed / years.expected
    uncertain = events.loc[~events.bounded, "start"].dt.year
    years["uncertain_starts"] = uncertain.value_counts().reindex(years.index, fill_value=0)
    years["usable"] = (years.observed == years.expected) & (years.uncertain_starts == 0)
    for column, output in [("EI30", "annual_R"), ("EI30_log", "R_log")]:
        total = retained.groupby(retained.start.dt.year)[column].sum()
        name = column.replace("EI30", "EI30_sum")
        years[name] = total.reindex(years.index, fill_value=0.)
        years[output] = years[name].where(years.usable)
    return events, years


def daily_proxy(folder):
    _, audit, monthly = rainfall(folder)
    daily = audit[["coverage", "complete"]].copy()
    daily["rain_mm"] = monthly.sum(axis=1, min_count=12)
    daily["MFI_mm"] = (monthly.pow(2).sum(axis=1) / daily.rain_mm.where(daily.rain_mm > 0)).where(daily.complete)
    reference = daily.loc[daily.complete & (daily.coverage >= .9), "MFI_mm"].mean()
    daily["R_proxy"] = 700 * daily.MFI_mm / reference
    daily["fill_source"] = "Supplied"
    return daily


def export(label, source, step, events, years, daily):
    storms = events.assign(energy_BF=events.energy, EI30_BF=events.EI30)
    annual = years.assign(R_BF=years.annual_R, EI30_sum_BF=years.EI30_sum)
    if label == "Logarithmic":
        storms = storms.assign(energy=events.energy_log, EI30=events.EI30_log)
        annual = annual.assign(annual_R=years.R_log, EI30_sum=years.EI30_sum_log)
    meta = dict(source=source, minutes=step, equation=label)
    folder = f"R_{label}_{source.removesuffix('.xlsx')}"
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr(folder + "/storms.csv", storms.assign(**meta).to_csv(index=False))
        z.writestr(folder + "/annual.csv", annual.assign(**meta).to_csv())
        z.writestr(folder + "/Montefrio_daily_MFI.csv", daily.to_csv())
    return folder + ".zip", buf.getvalue()


def hyetograph(depths, step, start, *, reference=False):
    """Use the same intensity scale for both two-hour designs."""
    minutes = np.arange(len(depths)) * step
    fig = go.Figure(go.Bar(
        x=minutes + step/2, y=depths * 60/step, width=step*.9,
        marker_color=np.where((minutes >= start) & (minutes < start+30),
                              "#e68136", "#238e93").tolist(),
        customdata=np.column_stack([minutes, minutes+step, depths]),
        hovertemplate="Minutes %{customdata[0]}–%{customdata[1]}<br>%{customdata[2]:.2f} mm"
                      "<br>%{y:.1f} mm/h<extra></extra>"))
    fig.add_vrect(x0=start, x1=start+30, fillcolor="#e68136", opacity=.15, line_width=0)
    fig.update_xaxes(title_text="Minutes from start", range=[0, max(step*len(depths), start+30)])
    fig.update_yaxes(title_text="Intensity (mm/h)", rangemode="tozero")
    if reference:
        fig.add_hline(y=12, line_dash="dot", line_width=2, line_color="#9984c9")
        fig.update_yaxes(range=[0, 52])
    return fig.update_layout(height=275, margin=dict(t=10, l=58, b=49, r=16), showlegend=False)


def comparison(years):
    fig = go.Figure()
    for key, name, color in [("annual_R", "Brown–Foster", "#238e93"),
                             ("R_log", "Logarithmic", "#e68136")]:
        fig.add_bar(x=years.index.astype(str), y=years[key], name=name, marker_color=color,
                    hovertemplate="%{x} · %{y:.1f}<extra>"+name+"</extra>")
    fig.update_xaxes(type="category")
    fig.update_yaxes(title_text="Annual erosivity", rangemode="tozero")
    return fig.update_layout(height=305, margin=dict(t=55, l=68, b=38, r=10),
                             legend=dict(orientation="h", y=1.02, yanchor="bottom"))


def window_diagram(depths, first):
    """Four ten-minute readings, with the selected three visibly bracketed."""
    bars = []
    for i, mm in enumerate(depths):
        x = 70 + 100*i
        y = 202 - 17*mm
        color = "#bd5620" if first <= i < first+3 else "#24797c"
        bars.append(f'<rect x="{x-34}" y="{y}" width="68" height="{202-y}" rx="4" fill="{color}"/>'
                    f'<text x="{x}" y="{y-9}">{mm} mm</text>'
                    f'<text x="{x}" y="230">{10*i}–{10*i+10}</text>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 270">
    <rect width="440" height="270" rx="16" fill="#eff7f5"/>
    <rect x="{24+first*100}" y="12" width="292" height="196" rx="9" fill="#fbe4cb"/>
    <g text-anchor="middle" fill="#163e46" font-family="sans-serif" font-size="18" font-weight="600">
    <text x="{170+first*100}" y="35">Selected half hour</text>
    {''.join(bars)}<text x="220" y="257" font-size="16">Minutes from start</text></g></svg>"""
