"""Tests for the next-month forecasts (climate_trends.Model_C_ML).

Checks that each model returns a forecast, dates its predictions by the
month predicted, never uses future months, saves the files the app reads,
and that the error bars cover what they claim.
"""

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_trends.Model_C_ML import (
    climatology, gradient_boost, SARIMA, month_to_forecast, conformal_q, interval_check,
)

MODELS = {
    "climatology": (climatology, "climatology_predictions.csv", "climatology_metrics.csv", "climatology_forecast.csv"),
    "gradient_boost": (gradient_boost, "gradient_boost_predictions.csv", "GradientBoost_metrics.csv",
                       "gradient_boost_forecast.csv"),
    "sarima": (SARIMA, "SARIMA_predictions.csv", "SARIMA_metrics.csv", "SARIMA_forecast.csv"),
}


# ==========================================================
# FIXTURES
# ==========================================================

@pytest.fixture
def temperature_data():
    """
    Synthetic monthly temperature data covering 10 years.

    The data contain:
    - a simple warming trend
    - seasonal variation
    - small deterministic variation
    """

    dates = pd.date_range(
        start="2015-01-01",
        periods=120,
        freq="MS",
    )

    months = np.arange(1, 121)

    seasonal = 5 * np.sin(2 * np.pi * (months % 12) / 12)
    trend = 0.02 * months
    noise = 0.2 * np.sin(months)

    temperatures = 15 + trend + seasonal + noise

    return xr.DataArray(
        temperatures,
        coords={"valid_time": dates},
        dims=["valid_time"],
        name="t2m",
    )


@pytest.fixture
def output_path(tmp_path):
    """
    Temporary output directory required by the model functions.
    """

    return str(tmp_path) + "/"


# ==========================================================
# CLIMATOLOGY TEST
# ==========================================================

def test_climatology_returns_forecast(
    temperature_data,
    output_path,
):
    """
    Check that the climatology model returns a finite
    next-month temperature forecast.
    """

    result = climatology(
        temperature_data,
        output_path,
    )

    assert np.isfinite(result["metrics"]["next_month"])


# ==========================================================
# GRADIENT BOOSTING TEST
# ==========================================================

def test_gradient_boost_returns_forecast(
    temperature_data,
    output_path,
):
    """
    Check that Gradient Boosting returns a finite
    next-month temperature forecast.
    """

    result = gradient_boost(
        temperature_data,
        output_path,
    )

    assert np.isfinite(result["metrics"]["next_month"])


# ==========================================================
# SARIMA TEST
# ==========================================================

def test_sarima_returns_forecast(
    temperature_data,
    output_path,
):
    """
    Check that SARIMA returns a finite
    next-month temperature forecast.
    """

    result = SARIMA(
        temperature_data,
        output_path,
    )

    assert np.isfinite(result["metrics"]["next_month"])


# ==========================================================
# NEXT-MONTH CHECK
# ==========================================================

def test_forecast_month_is_month_after_last(temperature_data):
    """
    The 120 months start in January 2015, so the next month is January 2025.
    """

    result = month_to_forecast(temperature_data.valid_time.values)

    assert result == pd.Timestamp("2025-01-01")


def test_missing_month_stops_the_forecast(temperature_data):
    """
    A gap in the series must raise an error instead of shifting the forecast.
    """

    with_gap = temperature_data.drop_isel(valid_time=50)

    with pytest.raises(ValueError, match="missing month"):
        month_to_forecast(with_gap.valid_time.values)


# ==========================================================
# ERROR-BAR HELPERS
# ==========================================================

@pytest.mark.parametrize("n, alpha", [(99, 0.1), (50, 0.05), (19, 0.05), (200, 0.2)])
def test_conformal_q_keeps_enough_scores_below(n, alpha):
    """
    At least ceil((n + 1)(1 - alpha)) of the scores must be at or below the
    returned size; this is what makes the band cover 1 - alpha of new months.
    """
    scores = np.random.default_rng(n).exponential(size=n)

    q = conformal_q(scores, alpha)

    assert np.sum(scores <= q) >= np.ceil((n + 1) * (1 - alpha))


def test_conformal_q_uses_largest_score_when_few_months():
    """
    With 5 scores, a 95% band cannot be estimated, so the largest score is used.
    """
    scores = np.array([0.3, 1.2, 0.7, 2.5, 0.1])

    assert conformal_q(scores, alpha=0.05) == 2.5


def test_interval_check_counts():
    """
    Values: one inside, one below and two above a band from 0 to 1.
    """
    actual = np.array([0.5, -1.0, 2.0, 3.0])

    check = interval_check(actual, np.zeros(4), np.ones(4))

    assert check == {"coverage": 0.25, "below": 0.25, "above": 0.5, "mean_width": 1.0}


# ==========================================================
# ALL MODELS
# ==========================================================

@pytest.mark.parametrize("name", MODELS)
def test_predictions_are_dated_by_the_month_predicted(name, temperature_data, output_path):
    """
    The 'actual' value on each row must be the temperature of the month in 'date'.
    """
    model, predictions_file, _, _ = MODELS[name]
    model(temperature_data, output_path)

    predictions = pd.read_csv(output_path + predictions_file, parse_dates=["date"])
    observed = temperature_data.to_series().loc[predictions["date"]].values

    np.testing.assert_allclose(predictions["actual"], observed)


@pytest.mark.parametrize("name", MODELS)
def test_no_future_months_are_used(name, make_monthly_t2m, tmp_path):
    """
    Changing the last 6 months must not change any test prediction for an
    earlier month: a model that changes them is looking into the future.
    """
    model, predictions_file, _, _ = MODELS[name]
    original = make_monthly_t2m(n_years=12)
    values = original.values.copy()
    values[-6:] += 5.0
    changed = original.copy(data=values)
    first_changed = pd.Timestamp(changed.valid_time.values[-6])

    runs = []
    for label, series in [("original", original), ("changed", changed)]:
        folder = str(tmp_path / label) + "/"
        os.makedirs(folder)
        model(series, folder)
        runs.append(pd.read_csv(folder + predictions_file, parse_dates=["date"]))

    before = runs[0]["date"] <= first_changed
    np.testing.assert_allclose(runs[0].loc[before, "prediction"], runs[1].loc[before, "prediction"])


@pytest.mark.parametrize("name", MODELS)
def test_saves_files_the_app_reads(name, temperature_data, output_path):
    """
    Metrics, predictions and forecast files must keep their columns and metric names.
    """
    model, predictions_file, metrics_file, forecast_file = MODELS[name]
    result = model(temperature_data, output_path)

    metrics = pd.read_csv(output_path + metrics_file)
    predictions = pd.read_csv(output_path + predictions_file)
    forecast = pd.read_csv(output_path + forecast_file)

    assert list(metrics.columns) == ["Metric", "Value", "Unit"]
    assert {"RMSE", "MAE", "R2"} <= set(metrics["Metric"])
    assert list(predictions.columns) == ["date", "actual", "prediction", "lower", "upper",
                                         "error_lower", "error_upper"]
    assert list(forecast.columns) == ["model", "forecast_month", "prediction", "lower", "upper",
                                      "error_lower", "error_upper"]
    assert forecast.loc[0, "forecast_month"] == "2025-01"
    assert forecast.loc[0, "lower"] <= forecast.loc[0, "prediction"] <= forecast.loc[0, "upper"]
    assert {"test_rmse", "test_mae", "test_coverage", "next_month"} <= set(result["metrics"])
    assert all(os.path.exists(path) for path in result["artifacts"])


# ==========================================================
# MODEL BEHAVIOUR
# ==========================================================

def test_climatology_is_exact_on_a_pure_seasonal_cycle(make_monthly_t2m, output_path):
    """
    Without trend or noise, every year repeats, so climatology must be exact.
    """
    t2m = make_monthly_t2m(n_years=10, trend_per_decade=0.0, noise_sd=0.0)

    result = climatology(t2m, output_path)

    assert result["metrics"]["test_rmse"] == pytest.approx(0.0, abs=1e-9)
    assert result["metrics"]["next_month"] == pytest.approx(float(t2m[0]))


def test_gradient_boost_band_covers_about_95_percent(make_monthly_t2m, output_path):
    """
    On 30 years of simulated data with random noise, the 95% band must cover
    close to 95% of the test months.
    """
    t2m = make_monthly_t2m(n_years=30, trend_per_decade=0.0, noise_sd=1.0, seed=3)

    result = gradient_boost(t2m, output_path)

    assert 0.88 <= result["metrics"]["test_coverage"] <= 1.0


def test_duplicate_month_stops_the_forecast(temperature_data):
    """
    A month stored twice must raise an error.
    """
    doubled = xr.concat([temperature_data, temperature_data.isel(valid_time=[30])], dim="valid_time")

    with pytest.raises(ValueError, match="Duplicate"):
        month_to_forecast(doubled.valid_time.values)
