"""Daily gap experiments. Match Start 1's monthly model and random draw order."""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from iMPACTools import weather_lab as lab


def fill_weather(data, monthly, seed: int):
    rng = np.random.default_rng(seed)
    result = data.copy()
    for month, p in monthly.iterrows():
        dates = data.index.month == month
        missing_t = dates & data["temp"].isna()
        missing_r = dates & data["rain"].isna()
        result.loc[missing_t, "temp"] = rng.normal(p["mean"], p["sd"], missing_t.sum())
        wet = rng.random(missing_r.sum()) < p["p_wet"]
        depths = rng.gamma(p["shape"], p["scale"], missing_r.sum())
        result.loc[missing_r, "rain"] = np.where(wet, depths, 0.0)
    return result


def hidden_sample(raw, stride, seed):
    """Exclude the test dates before fitting either monthly distribution."""
    training = raw.copy()
    for column in raw:
        training.loc[raw[column].dropna().index[::stride], column] = np.nan
    predictions = fill_weather(training, lab.parameters(training), seed)
    return {
        key: pd.DataFrame({"Observed": raw[key], "Simulated": predictions[key]}).loc[
            training[key].isna() & raw[key].notna()
        ]
        for key in raw
    }


def export_weather(raw, filled, seed):
    """Use the notebook writer so every estimate retains its generated flag."""
    buffer = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(
        buffer, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        folder = Path(tmp) / f"Montefrio_Climate_{seed}"
        lab.save_weather(folder, raw, filled, seed)
        for file in sorted(folder.iterdir()):
            archive.write(file, f"{folder.name}/{file.name}")
    return buffer.getvalue()


def week_diagram(week):
    """Seven observed dates with distinct symbols for zero and unavailable readings."""
    tiles = []
    for j, (date, value) in enumerate(week.items()):
        x = 56 + j * 94
        if pd.isna(value):
            marker = f'<text x="{x}" y="183" fill="#9d481e" font-size="46">?</text>'
            label, colour = "Gap", "#9d481e"
        else:
            height = 5 * value
            marker = f'<rect x="{x-24}" y="{234-height}" width="48" height="{height}" rx="3" fill="#329caf"/>'
            label, colour = f"{value:g}", "#124d67"
        tiles.append(f"""
        <text x="{x}" y="95" font-size="21" fill="#344c54">{date:%d}</text>
        <rect x="{x-28}" y="110" width="56" height="128" rx="8" fill="#ffffff"
              stroke="{'#b45d31' if pd.isna(value) else '#729da1'}" stroke-width="2"
              stroke-dasharray="{'6 5' if pd.isna(value) else 'none'}"/>
        {marker}
        <path d="M{x-27} 135h13m-13 25h9m-9 25h13m-13 25h9" stroke="#416e76" stroke-width="2"/>
        <text x="{x}" y="274" font-size="23" font-weight="bold" fill="{colour}">{label}</text>""")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="676" height="322" viewBox="0 0 676 322">
    <title>Daily rain in millimetres. A question mark means the reading is missing.</title>
    <rect width="676" height="322" rx="20" fill="#eaf4f1"/>
    <path d="M0 60Q86 19 186 60T388 60T581 58L676 40V69H0Z" fill="#d0e7dc"/>
    <g font-family="Arial,sans-serif" text-anchor="middle" font-weight="600">
    <text x="338" y="39" font-size="25" fill="#143f46">{week.index[0]:%B %Y} · Rainfall (mm)</text>
    {''.join(tiles)}
    </g></svg>"""
