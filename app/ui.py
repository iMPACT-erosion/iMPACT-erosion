"""Shared visual theme, simple feedback cards and export helpers for iMPACT Streamlit."""

from __future__ import annotations

import io
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from iMPACTools.learning import CHECKS
from iMPACTools.sediment_budget import save as save_budget

PALETTE = {
    "teal": "#0d7367",
    "deep_teal": "#1b5e6c",
    "accent": "#cf5a20",
    "sand": "#d99b52",
    "channel": "#9b7d56",
    "outlet": "#1e527e",
    "sink": "#2d6fb8",
    "source": "#c0392b",
    "ink": "#163544",
    "muted": "#58707c",
    "surface": "#f3f8f7",
    "border": "#d5e4e1",
}


def apply_theme() -> None:
    """Apply dark- and light-mode-safe CSS matching the iMPACT palette."""
    st.markdown(
        f"""
        <style>
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }}
        h1, h2, h3 {{ letter-spacing: -0.015em; }}
        div[data-testid="stMetric"] {{
            background: rgba(13, 115, 103, 0.14) !important;
            border: 1px solid rgba(13, 115, 103, 0.40) !important;
            border-radius: 14px;
            padding: 14px 18px;
        }}
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] {{
            color: inherit !important;
        }}
        .impact-hero {{
            background: rgba(13, 115, 103, 0.12) !important;
            border: 1px solid rgba(13, 115, 103, 0.35) !important;
            border-radius: 16px;
            padding: 18px 22px;
            margin: 0.4rem 0 1.2rem 0;
            color: inherit !important;
        }}
        .impact-callout {{
            background: rgba(13, 115, 103, 0.14) !important;
            border-left: 4px solid {PALETTE['teal']} !important;
            border-radius: 10px;
            padding: 12px 16px;
            margin: 0.6rem 0 0.9rem 0;
            color: inherit !important;
            font-size: 0.96rem;
        }}
        .impact-warn {{
            background: rgba(207, 90, 32, 0.16) !important;
            border-left: 4px solid {PALETTE['accent']} !important;
            border-radius: 10px;
            padding: 12px 16px;
            margin: 0.6rem 0 0.9rem 0;
            color: inherit !important;
            font-size: 0.95rem;
        }}
        div.stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            margin-bottom: 0.6rem;
        }}
        div.stTabs [data-baseweb="tab"] {{
            border-radius: 8px;
            padding: 6px 14px;
        }}
        /* Put lesson interactive controls ABOVE the multipage lesson list */
        [data-testid="stSidebarContent"] {{
            display: flex !important;
            flex-direction: column !important;
        }}
        [data-testid="stSidebarHeader"] {{
            order: 0 !important;
        }}
        [data-testid="stSidebarUserContent"] {{
            order: 1 !important;
            padding-top: 0.4rem !important;
            padding-bottom: 0.6rem !important;
        }}
        [data-testid="stSidebarNav"] {{
            order: 2 !important;
            border-top: 1px solid rgba(128, 150, 155, 0.28);
            margin-top: 0.6rem !important;
            padding-top: 0.7rem !important;
        }}
        [data-testid="stSidebarNav"]::before {{
            content: "LESSONS";
            display: block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            opacity: 0.6;
            padding: 0 1rem 0.35rem 1rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def list_sites(required_rel: str = "topo/dem_catchment.tif") -> list[str]:
    base = ROOT / "Case_studies"
    return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / required_rel).is_file())


def clean_plotly(fig, height: int = 380):
    """Apply transparent theme-adaptive Plotly styling."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=42, b=36),
    )
    return fig


def render_checkpoint(lesson: str) -> None:
    """Display one quick reasoning check from iMPACTools.learning.CHECKS."""
    question, answer, why, other, hint = CHECKS[lesson]
    options = [answer, other]
    if int(lesson.split()[1]) % 3 != (1 if lesson.startswith("Start") else 2):
        options.reverse()

    st.subheader("Quick check")
    choice = st.radio(question, options=options, index=None, horizontal=True, key=f"ckpt_{lesson}")
    if choice == answer:
        st.success(f"**Correct.** {why}")
    elif choice is not None:
        st.warning(f"**Not quite.** {hint}")


def build_budget_zip(data, run, capacity: float, retention: int) -> bytes:
    """Package the six aligned GeoTIFFs and budget.csv into an in-memory zip."""
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmpdir:
        dest = Path(tmpdir) / f"{data.site}_Budget"
        save_budget(dest, data, run, capacity, retention)
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file in sorted(dest.iterdir()):
                zf.write(file, arcname=file.name)
    return buf.getvalue()
