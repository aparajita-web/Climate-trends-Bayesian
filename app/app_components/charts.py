"""Plotly charts for the dashboard pages.

Each function takes data already read by data.py and returns a styled
Plotly figure: recent months with the forecast, warming stripes, the annual
record with its Bayesian trend, the three forecasts side by side, the
warming rate of every city, monthly anomalies and the test-period track record.
It also builds the thin stripes band shown at the top of every page.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from app.app_components.data import NORMAL_YEARS, STRIPES_BASELINE
from app.app_components.styles import COLORS, DIVERGING, style_figure

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def transparent(hex_color, alpha):
    """Turn '#RRGGBB' into an rgba() colour with the given opacity."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def recent_chart(history, month, forecast, color):
    """The last 24 observed months, then the forecast with its interval."""
    recent = history.tail(24)
    fig = go.Figure()
    fig.add_vrect(x0=recent["date"].iloc[-1], x1=month + pd.Timedelta(days=20),
                  fillcolor=COLORS["muted"], opacity=0.08, line_width=0, layer="below")
    fig.add_trace(go.Scatter(
        x=recent["date"], y=recent["actual"], mode="lines",
        line=dict(width=2, color=COLORS["text"]),
        hovertemplate="%{x|%b %Y}: %{y:.1f} °C observed<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[month], y=[forecast["prediction"]], mode="markers",
        marker=dict(size=11, color=color, line=dict(width=2, color=COLORS["surface"])),
        error_y=dict(type="data", symmetric=False, thickness=2, width=6, color=color,
                     array=[forecast["upper"] - forecast["prediction"]],
                     arrayminus=[forecast["prediction"] - forecast["lower"]]),
        hovertemplate=(f"{month:%b %Y}: %{{y:.1f}} °C forecast<br>"
                       f"{forecast['lower']:.1f} to {forecast['upper']:.1f} °C<extra></extra>"),
    ))
    return style_figure(fig, 240, yaxis_title="°C", xaxis_tickformat="%b %Y", hovermode="closest")


def stripes_anomaly(annual):
    """Each year's annual mean minus the 1950–1980 average, and the largest size of that difference."""
    baseline = annual.loc[annual["year"].between(*STRIPES_BASELINE), "mean"].mean()
    anomaly = annual["mean"] - baseline
    return anomaly, float(anomaly.abs().max())


def stripes_band(annual):
    """HTML for a thin full-width bar of warming stripes."""
    anomaly, limit = stripes_anomaly(annual)
    colors = sample_colorscale(DIVERGING, ((anomaly / limit + 1) / 2).tolist())
    width = 100 / len(colors)
    stops = ", ".join(f"{color} {i * width:.3f}% {(i + 1) * width:.3f}%" for i, color in enumerate(colors))
    return f'<div class="stripes-band" style="background: linear-gradient(90deg, {stops})"></div>'


def stripes_chart(annual):
    """One coloured bar per year: blue colder, red warmer than the baseline."""
    anomaly, limit = stripes_anomaly(annual)
    fig = go.Figure(go.Bar(
        x=annual["year"], y=np.ones(len(annual)), customdata=anomaly,
        marker=dict(color=anomaly, colorscale=DIVERGING, cmin=-limit, cmax=limit, line_width=0),
        hovertemplate=(f"%{{x}}: %{{customdata:+.2f}} °C vs "
                       f"{STRIPES_BASELINE[0]}–{STRIPES_BASELINE[1]}<extra></extra>"),
    ))
    style_figure(fig, 110, bargap=0, margin=dict(l=0, r=0, t=0, b=0))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def record_chart(annual, series, trend, beta0):
    """Annual values with the Bayesian trend line and its 68% band.

    trend: slope and errors in °C per decade; beta0: posterior row of the
    level at the middle of the record. The band adds the level and slope
    errors in quadrature.
    """
    years = annual["year"].to_numpy()
    values = annual[series].to_numpy()
    decades = (years - years.mean()) / 10
    line = beta0["Median"] + trend["trend"] * decades
    level_error = (beta0["Upper_68CI"] - beta0["Lower_68CI"]) / 2
    slope_error = (trend["minus"] + trend["plus"]) / 2
    half_band = np.sqrt(level_error ** 2 + (slope_error * decades) ** 2)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years, y=line + half_band, mode="lines", line_width=0, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=years, y=line - half_band, mode="lines", line_width=0, fill="tonexty",
        fillcolor=transparent(COLORS["trend"], 0.22), name="68% credible band", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=years, y=line, mode="lines", line=dict(color=COLORS["trend"], width=2), name="Bayesian trend",
        hovertemplate="%{y:.2f} °C trend<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=years, y=values, mode="lines+markers", name="ERA5",
        line=dict(color=COLORS["text"], width=1.5), marker=dict(size=4),
        hovertemplate="%{x}: %{y:.2f} °C<extra></extra>",
    ))
    fig.data[0].showlegend = False
    return style_figure(fig, 330, yaxis_title="°C", hovermode="x unified", showlegend=True,
                        legend=dict(orientation="h", y=1.08, x=0, font_color=COLORS["text"]))


def forecast_comparison_chart(forecasts, models, context, month):
    """Each model's forecast and interval, with the normal and last year's value."""
    fig = go.Figure()
    for key, result in forecasts.items():
        model = models[key]
        fig.add_trace(go.Scatter(
            x=[result["prediction"]], y=[model["name"]], mode="markers",
            marker=dict(size=12, color=model["color"], line=dict(width=2, color=COLORS["surface"])),
            error_x=dict(type="data", symmetric=False, thickness=3, width=0, color=model["color"],
                         array=[result["upper"] - result["prediction"]],
                         arrayminus=[result["prediction"] - result["lower"]]),
            hovertemplate=(f"{model['name']}: %{{x:.1f}} °C<br>"
                           f"{result['lower']:.1f} to {result['upper']:.1f} °C<extra></extra>"),
        ))
    # Label the lower reference line on its left and the higher one on its right
    references = sorted([(context["normal"], f"Normal {NORMAL_YEARS[0]}–{NORMAL_YEARS[1]}", "dot"),
                         (context["last_year"], f"{month.year - 1} observed", "solid")])
    for (value, label, dash), side in zip(references, ["top left", "top right"]):
        if np.isfinite(value):
            fig.add_vline(x=value, line=dict(color=COLORS["muted"], width=1, dash=dash),
                          annotation_text=label, annotation_font_color=COLORS["muted"],
                          annotation_position=side)
    # Space above the first row for the reference labels
    return style_figure(fig, 270, xaxis_title="°C", margin=dict(l=130, r=16, t=8, b=40),
                        yaxis=dict(range=[len(forecasts) - 0.5, -1], showgrid=False))


def city_trends_chart(trends, highlight=None):
    """Warming rate of each city with its 68% interval."""
    fig = go.Figure()
    for city, trend in trends.items():
        color = COLORS["trend"] if highlight in (None, city) else COLORS["axis"]
        fig.add_trace(go.Scatter(
            x=[trend["trend"]], y=[city], mode="markers+text",
            marker=dict(size=10, color=color),
            error_x=dict(type="data", symmetric=False, thickness=3, width=0, color=color,
                         array=[trend["plus"]], arrayminus=[trend["minus"]]),
            text=[f"{trend['trend']:.2f}"], textposition="top center",
            textfont=dict(color=COLORS["text"]),
            hovertemplate=(f"{city}: %{{x:.2f}} °C per decade<br>68% interval "
                           f"{trend['trend'] - trend['minus']:.2f} to "
                           f"{trend['trend'] + trend['plus']:.2f}<extra></extra>"),
        ))
    upper = max(t["trend"] + t["plus"] for t in trends.values())
    return style_figure(fig, 70 + 55 * len(trends), margin=dict(l=70, r=16, t=24, b=40),
                        xaxis=dict(title="°C per decade", range=[0, upper * 1.2], gridcolor=COLORS["grid"],
                                   showgrid=True),
                        yaxis=dict(range=[len(trends) - 0.5, -0.8], showgrid=False))


def anomaly_heatmap(table):
    """Month x year grid, coloured by the difference from the 1991–2020 normal."""
    limit = float(np.nanpercentile(np.abs(table.to_numpy()), 99))
    fig = go.Figure(go.Heatmap(
        z=table.to_numpy(), x=table.columns, y=[MONTH_NAMES[m - 1] for m in table.index],
        colorscale=DIVERGING, zmin=-limit, zmax=limit, xgap=1, ygap=1,
        colorbar=dict(title="°C", thickness=10, outlinewidth=0, tickfont_color=COLORS["muted"]),
        hovertemplate="%{y} %{x}: %{z:+.1f} °C<extra></extra>",
    ))
    return style_figure(fig, 320, yaxis=dict(autorange="reversed", showgrid=False),
                        margin=dict(l=40, r=8, t=8, b=30))


def track_record_chart(predictions, color):
    """Test-period predictions with their interval, against what was observed."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=predictions["date"], y=predictions["upper"], mode="lines",
                             line_width=0, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=predictions["date"], y=predictions["lower"], mode="lines", line_width=0, fill="tonexty",
        fillcolor=transparent(color, 0.25), name="Interval", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=predictions["date"], y=predictions["prediction"], mode="lines", name="Forecast",
        line=dict(color=color, width=2), hovertemplate="%{y:.1f} °C forecast<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=predictions["date"], y=predictions["actual"], mode="lines", name="Observed",
        line=dict(color=COLORS["text"], width=1.5), hovertemplate="%{y:.1f} °C observed<extra></extra>",
    ))
    fig.data[0].showlegend = False
    style_figure(fig, 340, yaxis_title="°C", hovermode="x unified", showlegend=True,
                 legend=dict(orientation="h", y=1.1, x=0, font_color=COLORS["text"]))
    # Open on the last five years; the slider below the chart shows the rest
    end = predictions["date"].iloc[-1] + pd.Timedelta(days=15)
    fig.update_xaxes(range=[end - pd.DateOffset(years=5), end], fixedrange=False,
                     rangeslider=dict(visible=True, thickness=0.1, bgcolor=COLORS["background"]))
    return fig
