"""Read the pipeline results for each city, for the dashboard pages.

Reads the CSV files in output/<City>/ (monthly series, Bayesian trend,
forecasts, test-period predictions and metrics) and returns them as
DataFrames and dictionaries. Files are read once and kept in Streamlit's cache.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app.app_components.styles import MODEL_COLORS

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"

CITIES = ["Paris", "Berlin", "Kolkata", "Hanoi"]

# Years of the climate normal and of the warming-stripes baseline
NORMAL_YEARS = (1991, 2020)
STRIPES_BASELINE = (1950, 1980)

MODELS = {
    "sarima": {
        "name": "SARIMA",
        "help": "Seasonal ARIMA on the monthly series (statsmodels).",
        "forecast": "SARIMA_forecast.csv",
        "metrics": "SARIMA_metrics.csv",
        "predictions": "SARIMA_predictions.csv",
        "color": MODEL_COLORS["sarima"],
    },
    "gb": {
        "name": "Gradient boosting",
        "help": "HistGradientBoostingRegressor on calendar and lagged features.",
        "forecast": "gradient_boost_forecast.csv",
        "metrics": "GradientBoost_metrics.csv",
        "predictions": "gradient_boost_predictions.csv",
        "color": MODEL_COLORS["gb"],
    },
    "clim": {
        "name": "Climatology",
        "help": "The median of the same calendar month in past years.",
        "forecast": "climatology_forecast.csv",
        "metrics": "climatology_metrics.csv",
        "predictions": "climatology_predictions.csv",
        "color": MODEL_COLORS["clim"],
    },
}

# Bayesian trend files: annual mean and warmest month of each year
SERIES = {
    "mean": {"name": "Annual mean", "run": "ModelA_average_temp", "trend": "Average"},
    "max": {"name": "Warmest month", "run": "ModelA_max_temp", "trend": "Extreme"},
}


def read_csv(city, file_name):
    """Read one result file of a city, with a clear message if it is missing."""
    path = OUTPUT_DIR / city / file_name
    if not path.exists():
        raise FileNotFoundError(f"{file_name} not found for {city}. Run the pipeline for this city first.")
    return pd.read_csv(path)


@st.cache_data
def load_history(city):
    """Monthly mean temperature (°C), one row per month."""
    df = read_csv(city, "dataset.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["actual"]).sort_values("date")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    return df[["date", "year", "month", "actual"]]


def annual_series(history):
    """Annual mean and warmest month, for complete years only (12 months)."""
    yearly = history.groupby("year")["actual"].agg(mean="mean", max="max", n_months="size")
    return yearly[yearly["n_months"] == 12].drop(columns="n_months").reset_index()


@st.cache_data
def load_trend(city, series="mean"):
    """Warming trend in °C per decade, with its 68% error bars."""
    row = read_csv(city, "warming_trend_per_decade.csv").iloc[0]
    prefix = SERIES[series]["trend"]
    return {
        "trend": float(row[f"{prefix}_Trend"]),
        "minus": float(row[f"{prefix}_Minus_Error"]),
        "plus": float(row[f"{prefix}_Plus_Error"]),
    }


@st.cache_data
def load_posterior(city, series="mean"):
    """Posterior summary, R-hat and ESS of the Bayesian trend model."""
    run = SERIES[series]["run"]
    posterior = read_csv(city, f"{run}posterior_values.csv").set_index("Parameter")
    rhat = read_csv(city, f"{run}rhat.csv")["Rhat"]
    ess = read_csv(city, f"{run}ess.csv")["ESS"]
    return {"posterior": posterior, "rhat_max": float(rhat.max()), "ess_min": float(ess.min())}


@st.cache_data
def load_forecasts(city):
    """Next-month forecast and interval of each model (°C)."""
    forecasts = {}
    for key, model in MODELS.items():
        row = read_csv(city, model["forecast"]).iloc[0]
        forecasts[key] = {name: float(row[name]) for name in ["prediction", "lower", "upper"]}
    return forecasts


@st.cache_data
def load_predictions(city, model_key):
    """Test-period predictions of one model, with the observed values."""
    df = read_csv(city, MODELS[model_key]["predictions"])
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_metrics(city):
    """Test-period scores of each model: MAE, RMSE, R² and interval coverage."""
    metrics = {}
    for key, model in MODELS.items():
        table = read_csv(city, model["metrics"])
        scores = dict(zip(table["Metric"].str.strip().str.upper(), table["Value"].astype(float)))
        predictions = load_predictions(city, key)
        inside = predictions["actual"].between(predictions["lower"], predictions["upper"])
        scores["COVERAGE"] = float(inside.mean())
        scores["N_TEST"] = len(predictions)
        metrics[key] = scores
    return metrics


@st.cache_data
def load_data_info(city):
    """Grid box, period and train/test split of the city's data."""
    info = read_csv(city, "data_info.csv")
    return dict(zip(info["Specification"], info["Value"]))


@st.cache_data
def forecast_month(city):
    """The month the models forecast (first day of the month)."""
    return pd.Timestamp(read_csv(city, "forecast_next_month.csv")["Forecast_Month"].iloc[0])


def best_model(metrics):
    """Key of the model with the lowest test-period MAE."""
    return min(metrics, key=lambda key: metrics[key]["MAE"])


def same_month_context(history, month):
    """The same calendar month one year earlier, and its 1991–2020 normal."""
    same_month = history[history["month"] == month.month]
    last_year = same_month[same_month["year"] == month.year - 1]["actual"]
    normal = same_month[same_month["year"].between(*NORMAL_YEARS)]["actual"].mean()
    return {
        "last_year": float(last_year.iloc[0]) if not last_year.empty else np.nan,
        "normal": float(normal),
    }


def monthly_anomaly(history):
    """Each month's difference from its 1991–2020 normal, as a month x year table."""
    normals = history[history["year"].between(*NORMAL_YEARS)].groupby("month")["actual"].mean()
    anomaly = history.assign(anomaly=history["actual"] - history["month"].map(normals))
    return anomaly.pivot(index="month", columns="year", values="anomaly")
