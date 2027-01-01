"""Start 7 · Nomograph experiment, field comparisons and notebook exports."""
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import plotly.graph_objects as go

from iMPACTools.erodibility import epic_k


def terms(silt, clay, vfs, om, structure, permeability):
    """Signed nomograph contributions in the SI units used in Start 7."""
    m = (silt + vfs) * (100 - clay)
    scale = .1317 / 100
    return (scale * 2.1e-4 * (12 - om) * m**1.14,
            scale * 3.25 * (structure - 2), scale * 2.5 * (permeability - 3))


def estimate(samples, share):
    field = samples.copy()
    field["oc_to_om"] = 1.724
    field["vfs_share"] = share
    field["OM_raw"] = field.OC * field.oc_to_om
    field["OM"] = field.OM_raw.clip(upper=4)
    field["VFS"] = field.sand * share
    if not 0 <= share <= 1 or ((field.silt + field.VFS > 70) |
                                 (field.silt + field.clay + field.VFS > 100)).any():
        raise ValueError("Reduce the very fine fraction to stay within the nomograph limits.")
    field["texture_OM"], field["structure"], field["permeability"] = terms(
        field.silt, field.clay, field.VFS, field.OM, field.S, field.Pclass)
    field["K"] = field.texture_OM + field.structure + field.permeability
    field["K_EPIC"] = epic_k(field.sand, field.silt, field.clay, field.OC)
    if not np.isfinite(field[["K", "K_EPIC"]]).all().all() or (field.K <= 0).any():
        raise ValueError("Check the erodibility estimates before ranking sites.")
    field["delta_K"] = field.K_EPIC - field.K
    return field


def priorities(field, n):
    # Break ties in the original sample order, as in the notebook.
    nom = field.K.rank(ascending=False, method="first") <= n
    epic = field.K_EPIC.rank(ascending=False, method="first") <= n
    return np.select([nom & epic, nom, epic], ["Both", "Nomograph only", "EPIC only"], "Neither")


def texture_picture(sand, silt, clay, vfs):
    """Very fine sand is a subset of sand, never an extra texture fraction."""
    blocks = []
    x = 20
    for value, colour in [(vfs, "#995821"), (sand-vfs, "#e4b466"),
                          (silt, "#378781"), (clay, "#80594e")]:
        blocks.append(f'<rect x="{x}" y="48" width="{4*value}" height="42" fill="{colour}"/>')
        x += 4*value
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 142">
    <rect width="440" height="142" fill="#eff7f5" rx="14"/>
    <g font-family="sans-serif" font-size="17" font-weight="600" fill="#163e46">
    <text x="20" y="32">Sand {sand}%</text><text x="178" y="32">Silt {silt}%</text>
    <text x="319" y="32">Clay {clay}%</text>{''.join(blocks)}
    <rect x="20" y="108" width="15" height="15" fill="#995821"/>
    <text x="45" y="122">Very fine sand · {vfs:g}% of the whole soil</text></g></svg>"""


def point_map(field, audit, *, pair=None, groups=None):
    fig = go.Figure()
    # Local offsets keep metre labels short on phone screens.
    west, south = audit.X.min(), audit.Y.min()

    def layer(rows, name, symbol, colour, size, missing=False):
        if rows.empty:
            return
        text = [f"{r.ID} · {r.status}" if missing else
                f"{r.ID}<br>Nomograph {r.K:.4f}<br>EPIC {r.K_EPIC:.4f}" for r in rows.itertuples()]
        fig.add_scatter(x=rows.X-west, y=rows.Y-south, mode="markers", name=name,
                        marker=dict(symbol=symbol, color=colour, size=size,
                                    line=dict(width=.7, color="#ffffff")),
                        customdata=rows.ID.tolist(), text=text,
                        hovertemplate="%{text}<extra></extra>")
    excluded = audit.loc[(audit.status != "Ready") & audit.X.notna() & audit.Y.notna()]
    layer(excluded, "Incomplete", "x", "#91989e", 9, True)
    if pair is not None:
        layer(field, "Ready", "circle", "#32978d", 12)
        for letter, code, colour in zip("AB", pair, ["#1770ae", "#d86827"]):
            row = field.loc[field.ID == code].iloc[0]
            fig.add_annotation(x=row.X-west, y=row.Y-south, text=letter, showarrow=True,
                               ax=0, ay=-24 if letter == "A" else 24,
                               arrowcolor=colour, bgcolor=colour, font=dict(color="white"))
    else:
        for name, symbol, colour in [("Neither", "circle", "#9aa7ad"),
                                     ("Nomograph only", "diamond", "#1a9988"),
                                     ("EPIC only", "square", "#d86827"),
                                     ("Both", "star", "#9164bf")]:
            layer(field.loc[groups == name], name, symbol, colour, 9 if name == "Neither" else 14)
    fig.update_xaxes(title_text="East (m)", constrain="domain")
    fig.update_yaxes(title_text="North (m)", scaleanchor="x", scaleratio=1)
    fig.update_layout(height=395, margin=dict(t=65, b=50, l=62, r=22),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", font_size=11),
                      clickmode="event+select" if pair else "event")
    return fig


def ranking_plot(field, groups):
    top = 1.08 * field[["K", "K_EPIC"]].max().max()
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line=dict(dash="dot", color="#929da6"))
    for name, symbol, colour in [("Neither", "circle", "#9aa7ad"),
                                 ("Nomograph only", "diamond", "#1a9988"),
                                 ("EPIC only", "square", "#d86827"),
                                 ("Both", "star", "#9164bf")]:
        rows = field.loc[groups == name]
        if len(rows):
            fig.add_scatter(x=rows.K, y=rows.K_EPIC, text=rows.ID, mode="markers", name=name,
                            marker=dict(size=11, symbol=symbol, color=colour),
                            hovertemplate="%{text}<br>Nomograph %{x:.4f}<br>EPIC %{y:.4f}<extra>%{fullData.name}</extra>")
    fig.update_xaxes(title_text="Nomograph K", range=[0, top], constrain="domain")
    fig.update_yaxes(title_text="EPIC K", range=[0, top], scaleanchor="x", constrain="domain")
    return fig.update_layout(height=395, margin=dict(t=65, b=50, l=62, r=22),
                             legend=dict(orientation="h", y=1.02, yanchor="bottom", font_size=11))


def export(site, model, field, audit):
    table = field.assign(K_nomograph=field.K, equation=model)
    if model == "EPIC":
        table["K"] = table.K_EPIC
    points = table[["ID", "X", "Y", "K"]].rename(columns={"K": "Z"})
    sheet, buf = BytesIO(), BytesIO()
    points.to_excel(sheet, index=False, engine="openpyxl")
    folder = f"{site}_K_{model}_VFS{round(100*field.vfs_share.iloc[0])}"
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr(folder + "/K_factor.xlsx", sheet.getvalue())
        z.writestr(folder + "/calculation.csv", table.to_csv(index=False))
        z.writestr(folder + "/audit.csv", audit.to_csv(index=False))
    return folder + ".zip", buf.getvalue()
