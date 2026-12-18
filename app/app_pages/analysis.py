"""Analysis page: the warming trend and forecast results for one city.

Shows the Bayesian warming trend (headline, warming stripes, annual record
with its credible band, model parameters and convergence checks), monthly
anomalies, the warming rate of every city, the three next-month forecasts,
their test-period scores and track record, and the data behind them.
"""

import numpy as np
import pandas as pd
import streamlit as st

from app.app_components import charts
from app.app_components.data import (CITIES, MODELS, NORMAL_YEARS, OUTPUT_DIR, SERIES, STRIPES_BASELINE,
                                     annual_series, best_model, forecast_month, load_data_info, load_forecasts,
                                     load_history, load_metrics, load_posterior, load_predictions, load_trend,
                                     monthly_anomaly, same_month_context)
from app.app_components.layout import city_picker, footer

CHART_CONFIG = {"displayModeBar": False}


def analysis_page():
    city = city_picker()

    # Read the city's results
    try:
        history = load_history(city)
        trend = load_trend(city)
        metrics = load_metrics(city)
        forecasts = load_forecasts(city)
        month = forecast_month(city)
        info = load_data_info(city)
        city_trends = {name: load_trend(name) for name in CITIES}
    except FileNotFoundError as error:
        st.error(str(error))
        return

    annual = annual_series(history)
    first_year, last_year = int(annual["year"].min()), int(annual["year"].max())
    best_key = best_model(metrics)

    # Headline and warming stripes
    left, right = st.columns([7, 5], gap="large")
    with left:
        st.header(f"{city} has warmed {trend['trend']:.2f} °C per decade since {first_year}.")
        st.write(
            f"A Bayesian trend with AR(1) residuals, fitted to {len(annual)} complete years of ERA5 annual "
            f"means. The 68% credible interval runs from {trend['trend'] - trend['minus']:.2f} to "
            f"{trend['trend'] + trend['plus']:.2f} °C per decade."
        )
        warmest = annual.loc[annual["mean"].idxmax()]
        with st.container(horizontal=True):
            st.metric(f"Fitted rise, {first_year}–{last_year}",
                      f"+{trend['trend'] * (last_year - first_year) / 10:.1f} °C",
                      delta=f"{trend['trend']:.2f} °C per decade", delta_color="primary", delta_arrow="off",
                      chart_data=annual["mean"].round(2), chart_type="area",
                      help="The line shows the annual mean of each complete year.")
            st.metric(f"{month:%B %Y}, {MODELS[best_key]['name']}", f"{forecasts[best_key]['prediction']:.1f} °C",
                      help="Forecast of the model with the lowest test error.")
            st.metric("Warmest year", str(int(warmest["year"])),
                      help=f"Annual mean {warmest['mean']:.1f} °C. Complete years only.")
    with right, st.container(border=True, key="card_stripes"):
        st.markdown("**Warming stripes**")
        st.plotly_chart(charts.stripes_chart(annual), width="stretch", config=CHART_CONFIG)
        st.caption(f"Annual mean, {first_year}–{last_year}, against the {STRIPES_BASELINE[0]}–"
                   f"{STRIPES_BASELINE[1]} average, before most of the warming.")

    # Annual record and the trend model
    left, right = st.columns([7, 5], gap="large")
    with left, st.container(border=True, key="card_record"):
        st.subheader(f"{len(annual)} years of annual temperature")
        series = st.segmented_control("Series", list(SERIES), format_func=lambda key: SERIES[key]["name"],
                                      default="mean", required=True, key="series", label_visibility="collapsed")
        series_trend = load_trend(city, series)
        bayes = load_posterior(city, series)
        st.plotly_chart(charts.record_chart(annual, series, series_trend, bayes["posterior"].loc["beta0"]),
                        width="stretch", config=CHART_CONFIG)
        st.caption("ERA5 values, complete years only, with the Bayesian trend and its 68% credible band.")
        if st.toggle("Show table", key="record_table"):
            st.dataframe(annual.rename(columns={"year": "Year", "mean": "Annual mean (°C)",
                                                "max": "Warmest month (°C)"}),
                         width="stretch", hide_index=True)

    with right, st.container(border=True, key="card_model"):
        st.subheader("Trend model")
        st.caption("Straight line with year-to-year correlated residuals, sampled with emcee.")
        st.latex(r"\begin{aligned} T_t &= \beta_0 + \beta_1 t + \varepsilon_t \\"
                 r" \varepsilon_t &= \phi\,\varepsilon_{t-1} + \eta_t, \quad \eta_t \sim \mathcal{N}(0, \sigma^2)"
                 r" \end{aligned}")
        posterior = bayes["posterior"]
        phi = np.tanh(posterior.loc["psi", ["Median", "Lower_68CI", "Upper_68CI"]])
        st.markdown(f"**{SERIES[series]['name']}**")
        with st.container(horizontal=True):
            st.metric("Trend β₁", f"{series_trend['trend']:.3f} °C/decade",
                      help=f"68% interval −{series_trend['minus']:.3f} / +{series_trend['plus']:.3f}")
            st.metric("Level β₀", f"{posterior.loc['beta0', 'Median']:.2f} °C",
                      help="Temperature in the middle year of the record.")
        with st.container(horizontal=True):
            st.metric("Autocorrelation φ", f"{phi['Median']:.2f}",
                      help=f"68% interval {phi['Lower_68CI']:.2f} to {phi['Upper_68CI']:.2f}")
            st.metric("Residual σ", f"{posterior.loc['sigma', 'Median']:.2f} °C",
                      help="Size of the year-to-year noise.")
        st.markdown("**Convergence**")
        with st.container(horizontal=True):
            st.metric("Max R-hat", f"{bayes['rhat_max']:.3f}", help="Close to 1 means the chains agree.")
            st.metric("Min ESS", f"{bayes['ess_min']:,.0f}", help="Number of independent samples.")

    # Monthly anomalies and the four cities
    left, right = st.columns([8, 4], gap="large")
    with left, st.container(border=True, key="card_heatmap"):
        st.subheader(f"Every month since {history['year'].min()}")
        st.caption(f"Difference from each month's {NORMAL_YEARS[0]}–{NORMAL_YEARS[1]} normal.")
        st.plotly_chart(charts.anomaly_heatmap(monthly_anomaly(history)), width="stretch", config=CHART_CONFIG)
    with right, st.container(border=True, key="card_cities"):
        st.subheader("All cities")
        st.caption("Warming per decade of the annual mean, with the 68% credible interval.")
        st.plotly_chart(charts.city_trends_chart(city_trends, highlight=city), width="stretch", config=CHART_CONFIG)

    # Next-month forecasts and test scores
    left, right = st.columns([6, 6], gap="large")
    with left, st.container(border=True, key="card_forecast_compare"):
        st.subheader(f"{month:%B %Y}, three ways")
        st.caption(f"Each model forecasts next month's mean 2 m temperature from the record up to "
                   f"{history['date'].iloc[-1]:%B %Y}, with the interval it reports.")
        context = same_month_context(history, month)
        st.plotly_chart(charts.forecast_comparison_chart(forecasts, MODELS, context, month),
                        width="stretch", config=CHART_CONFIG)

    with right, st.container(border=True, key="card_scores"):
        st.subheader("Test-period scores")
        n_test = metrics[best_key]["N_TEST"]
        st.caption(f"Held-out months from {info['Testing Start'][:7]} on. Coverage is the share of "
                   "months that fell inside the model's interval.")
        scores = pd.DataFrame([{
            "Model": MODELS[key]["name"],
            "MAE": m["MAE"],
            "RMSE": m["RMSE"],
            "R²": m["R2"],
            "Coverage": m["COVERAGE"] * 100,
        } for key, m in metrics.items()])
        st.dataframe(scores, width="stretch", hide_index=True, column_config={
            "MAE": st.column_config.NumberColumn(format="%.2f °C"),
            "RMSE": st.column_config.NumberColumn(format="%.2f °C"),
            "R²": st.column_config.NumberColumn(format="%.3f"),
            "Coverage": st.column_config.NumberColumn(format="%.0f%%"),
        })
        st.caption(f"Lowest MAE: {MODELS[best_key]['name']}. Climatology is the baseline to beat.")

    # Track record over the test period
    with st.container(border=True, key="card_track"):
        st.subheader("Track record")
        track_key = st.segmented_control("Model", list(MODELS), format_func=lambda key: MODELS[key]["name"],
                                         default=best_key, required=True, key="track_model")
        predictions = load_predictions(city, track_key)
        st.plotly_chart(charts.track_record_chart(predictions, MODELS[track_key]["color"]),
                        width="stretch", config=CHART_CONFIG)
        st.caption(f"{metrics[track_key]['COVERAGE']:.0%} of the {metrics[track_key]['N_TEST']} test months, "
                   f"{predictions['date'].iloc[0]:%B %Y} to {predictions['date'].iloc[-1]:%B %Y}, "
                   "fell inside the interval. Drag the slider under the chart to see earlier years.")

    # The data and how it is processed
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True, key="card_data"):
        st.subheader("The data")
        st.caption("One reanalysis grid box per city, monthly, no gaps.")
        specs = pd.DataFrame({
            "": ["Source", "Variable", "Grid box", "Period", "Observations", "Split"],
            "Value": [
                "ERA5 monthly means, Copernicus C3S",
                "2 m air temperature",
                f"lat {info['Latitude']}, lon {info['Longitude']}",
                f"{history['date'].iloc[0]:%B %Y} to {history['date'].iloc[-1]:%B %Y}",
                f"{len(history)} months",
                f"{info['Training Observations']} train, {n_test} test",
            ],
        })
        st.dataframe(specs, width="stretch", hide_index=True)
        with st.container(horizontal=True):
            st.download_button("Monthly series (CSV)", (OUTPUT_DIR / city / "dataset.csv").read_bytes(),
                               file_name=f"{city}_monthly_t2m.csv", mime="text/csv", icon=":material/download:")
            st.download_button("Warming trend (CSV)",
                               (OUTPUT_DIR / city / "warming_trend_per_decade.csv").read_bytes(),
                               file_name=f"{city}_warming_trend.csv", mime="text/csv",
                               icon=":material/download:")

    with right, st.container(border=True, key="card_pipeline"):
        st.subheader("How a city gets processed")
        st.caption("One YAML configuration in, one folder of results out.")
        st.markdown(
            "1. **Download** · cdsapi or Open-Meteo, xarray: monthly ERA5 data.\n"
            "2. **Explore** · pandas, STL: annual means, anomalies and decomposition.\n"
            "3. **Fit trend** · emcee, ArviZ: AR(1) trend and convergence checks.\n"
            "4. **Forecast** · scikit-learn, statsmodels: three forecasting models.\n"
            "5. **Track** · MLflow: parameters, metrics and files of every run."
        )

    footer()
