"""Predict page: next month's temperature for one city and one model.

Shows the forecast with its interval, the other models' forecasts, the last
two years of observations, the same month last year and its normal, the
model's test error and the long-term warming trend.
"""

import streamlit as st

from app.app_components import charts
from app.app_components.data import (MODELS, NORMAL_YEARS, annual_series, forecast_month, load_forecasts,
                                     load_history, load_metrics, load_trend, same_month_context)
from app.app_components.layout import city_picker, footer


def prediction_page():
    left, right = st.columns(2, gap="large")

    with left:
        st.title("Next month's temperature, and how sure we are.")
        city = city_picker()
        model_key = st.segmented_control(
            "Model", list(MODELS), format_func=lambda key: MODELS[key]["name"], default="sarima",
            required=True, key="model", persist_state="session", width="stretch",
        )

    model = MODELS[model_key]
    history = load_history(city)
    month = forecast_month(city)
    forecasts = load_forecasts(city)
    forecast = forecasts[model_key]
    mae = load_metrics(city)[model_key]["MAE"]
    context = same_month_context(history, month)
    trend = load_trend(city)
    annual = annual_series(history)

    with left:
        st.caption(model["help"])
        st.write(
            f"Decadal forecasts the coming month's mean 2 m air temperature from "
            f"ERA5 data since {history['date'].iloc[0]:%B %Y}, interval included. "
            f"The record ends in {history['date'].iloc[-1]:%B %Y}."
        )
        with st.container(border=True, key="card_context"):
            col1, col2, col3 = st.columns(3)
            col1.metric(f"{month:%b} {month.year - 1}, observed", f"{context['last_year']:.1f} °C")
            col2.metric(f"{month:%b} normal", f"{context['normal']:.1f} °C",
                        help=f"Average {month:%B}, {NORMAL_YEARS[0]}–{NORMAL_YEARS[1]}.")
            col3.metric("Test error (MAE)", f"{mae:.2f} °C", help="Mean absolute error on held-out months.")
        with st.container(border=True, key="card_trend"):
            st.metric(
                f"Long-term warming, {history['year'].min()} onwards", f"+{trend['trend']:.2f} °C per decade",
                help="Bayesian trend with AR(1) residuals, fitted to the annual means. The line shows the "
                     "annual mean of each complete year.",
                delta=f"+{trend['trend'] * (annual['year'].iloc[-1] - annual['year'].iloc[0]) / 10:.1f} °C "
                      f"since {annual['year'].iloc[0]}",
                delta_color="primary", delta_arrow="off", chart_data=annual["mean"].round(2), chart_type="area",
            )
            st.caption(f"68% credible interval {trend['trend'] - trend['minus']:.2f} to "
                       f"{trend['trend'] + trend['plus']:.2f} °C per decade")

    with right, st.container(border=True, key="card_forecast"):
        st.html(
            f'<div class="forecast-head"><div><div class="forecast-month">{month:%B %Y}</div>'
            f'<div class="forecast-where">{city}, the month after the record ends</div></div>'
            f'<div class="model-chip"><i style="background:{model["color"]}"></i>{model["name"]}</div></div>'
            f'<div class="forecast-value">{forecast["prediction"]:.1f}<span>°C</span></div>'
            f'<div class="forecast-interval">{forecast["lower"]:.1f} to {forecast["upper"]:.1f} °C, '
            f'{model["name"]} prediction interval</div>'
            '<div class="forecast-chips">' + "".join(
                f'<span class="model-chip{" active" if key == model_key else ""}">'
                f'<i style="background:{MODELS[key]["color"]}"></i>{MODELS[key]["name"]} '
                f'<b>{result["prediction"]:.1f} °C</b></span>'
                for key, result in forecasts.items()
            ) + "</div>"
        )
        st.plotly_chart(charts.recent_chart(history, month, forecast, model["color"]),
                        width="stretch", config={"displayModeBar": False})
        st.caption("Line: ERA5, last 24 months. Dot and bar: the forecast and its interval.")

    footer()
