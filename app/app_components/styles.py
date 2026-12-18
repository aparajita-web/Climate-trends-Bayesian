"""Colours, chart styling and page CSS for the dashboard.

COLORS is the one list of page colours: the Plotly charts use it directly and
app/styles.css reads it as CSS variables (--background, --surface, ...).
Streamlit's own widgets take the same colours from .streamlit/config.toml.
"""

from pathlib import Path

import streamlit as st

# Graphite and amber theme: near-black page, dark grey cards, amber accent
COLORS = {
    "background": "#16181D",
    "surface": "#20232A",
    "surface-tint": "#1C1F25",
    "text": "#ECEDEE",
    "muted": "#A1A7B3",
    "axis": "#7D8390",
    "border": "#2E323B",
    "grid": "rgba(255,255,255,0.08)",
    "trend": "#F2A33A",
    "shadow": "rgba(0,0,0,0.7)",
}

# One colour per forecasting model, safe for colour-blind readers on a dark page
MODEL_COLORS = {
    "sarima": "#338CED",
    "gb": "#E76624",
    "clim": "#00A888",
}

# Cold to warm: blue, grey for zero, red
DIVERGING = [[0.0, "#1B64BE"], [0.5, "#383838"], [1.0, "#EB4A4B"]]

CSS_FILE = Path(__file__).resolve().parents[1] / "styles.css"


def load_css():
    """Add the dashboard's CSS to the page, with COLORS as CSS variables."""
    variables = "".join(f"--{name}: {value};" for name, value in COLORS.items())
    st.html(f"<style>:root {{{variables}}}\n{CSS_FILE.read_text(encoding='utf-8')}</style>")


def style_figure(fig, height, **layout):
    """Give a Plotly figure the dashboard's transparent background, fonts and axes."""
    fig.update_layout(
        height=height,
        margin=dict(l=48, r=16, t=8, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Geist, sans-serif", size=12, color=COLORS["muted"]),
        hoverlabel=dict(bgcolor=COLORS["surface"], bordercolor=COLORS["border"], font=dict(color=COLORS["text"])),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["axis"], zeroline=False, fixedrange=True)
    fig.update_yaxes(gridcolor=COLORS["grid"], zeroline=False, fixedrange=True)
    fig.update_layout(**layout)
    return fig
