"""Forecast next month's temperature with three models.

Takes the monthly 2 m temperature series of one city (°C) and runs:
climatology (the typical value of each calendar month), gradient boosting
with error bars, and SARIMA. Each model is first tested on the last 20% of
the months, then refitted on all months to forecast the month after the
last stored month.

Each model saves its metrics, test predictions and forecast as CSV files
(plus a PNG plot for climatology and SARIMA) in the output folder, and
returns a result dictionary (params, metrics, artifacts) for MLflow.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX


# Settings shared by the three models

# 0.05 gives 95% error bars
ALPHA = 0.05

# Share of the months used for training; the rest are test months
TRAIN_FRACTION = 0.8

# Share of the most recent months used to set the size of the error bars
CALIBRATION_FRACTION = 0.25

# Gradient boosting settings (not tuned)
GB_PARAMS = dict(learning_rate=0.05, max_depth=6, max_iter=500, random_state=42)
N_LAGS = 12

# SARIMA orders: (p, d, q) and seasonal (P, D, Q, months)
SARIMA_ORDER = (2, 1, 2)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 12)


# Shared helpers

def conformal_q(scores, alpha=ALPHA):
    """Error size that 95% (1 - alpha) of the errors stay below.
    Rounded up slightly so the bars are not too narrow when there are few months."""
    scores = np.asarray(scores)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(scores, level, method="higher")


def month_to_forecast(time_index):
    """Check there is one value for every month, in order, with none missing.
    Return the month after the last stored month."""
    months = pd.DatetimeIndex(time_index).to_period("M")
    if months.has_duplicates:
        raise ValueError(f"Duplicate months in the series: {list(months[months.duplicated()][:5])}")
    if not months.is_monotonic_increasing:
        raise ValueError("The series is not sorted by time.")
    missing = pd.period_range(months[0], months[-1], freq="M").difference(months)
    if len(missing):
        raise ValueError(f"{len(missing)} missing month(s) in the series, e.g. {list(missing[:5])}")
    return (months[-1] + 1).to_timestamp()


def interval_check(actual, lower, upper):
    """How often the actual value is inside the band, below it or above it,
    and the average width of the band."""
    actual, lower, upper = (np.asarray(a, dtype=float) for a in (actual, lower, upper))
    return {
        "coverage": np.mean((actual >= lower) & (actual <= upper)),
        "below": np.mean(actual < lower),
        "above": np.mean(actual > upper),
        "mean_width": np.mean(upper - lower),
    }


def save_test_results(output_path, metrics_file, predictions_file, dates, actual, prediction, lower, upper):
    """Score the test months and save the metrics and predictions CSVs.
    Returns the scores."""
    actual, prediction, lower, upper = (np.asarray(a, dtype=float) for a in (actual, prediction, lower, upper))
    check = interval_check(actual, lower, upper)
    scores = {
        "rmse": np.sqrt(mean_squared_error(actual, prediction)),
        "mae": mean_absolute_error(actual, prediction),
        "r2": r2_score(actual, prediction),
        "coverage": check["coverage"],
        "mean_width": check["mean_width"],
    }

    pd.DataFrame({
        "Metric": ["RMSE", "MAE", "R2", "Interval_Coverage", "Average_Interval_Width"],
        "Value": [scores["rmse"], scores["mae"], scores["r2"], scores["coverage"], scores["mean_width"]],
        "Unit": ["°C", "°C", "-", "-", "°C"],
    }).to_csv(output_path + metrics_file, index=False)

    pd.DataFrame({
        "date": dates,
        "actual": actual,
        "prediction": prediction,
        "lower": lower,
        "upper": upper,
        "error_lower": prediction - lower,
        "error_upper": upper - prediction,
    }).to_csv(output_path + predictions_file, index=False)

    print(f"Test interval coverage: {scores['coverage']:.1%}")
    print(f"Metrics saved to {metrics_file}, predictions saved to {predictions_file}")
    return scores


def save_forecast(output_path, forecast_file, model_label, forecast_month, prediction, lower, upper):
    """Save and print the next-month forecast. Returns it as metrics."""
    pd.DataFrame({
        "model": [model_label],
        "forecast_month": [forecast_month.strftime("%Y-%m")],
        "prediction": [prediction],
        "lower": [lower],
        "upper": [upper],
        "error_lower": [prediction - lower],
        "error_upper": [upper - prediction],
    }).to_csv(output_path + forecast_file, index=False)

    print(f"{model_label} forecast for {forecast_month:%Y-%m}: {prediction:.2f} °C "
          f"({lower:.2f} to {upper:.2f} °C), saved to {forecast_file}")
    return {"next_month": prediction, "next_month_lower": lower, "next_month_upper": upper}


def result(name, params, test_scores, forecast, artifacts):
    """Result dictionary that main.py logs to MLflow."""
    return {
        "name": name,
        "params": params,
        "metrics": {**{f"test_{k}": v for k, v in test_scores.items()}, **forecast},
        "artifacts": artifacts,
    }


# Climatology

def climatology(t2m, output_path, alpha=ALPHA):
    """Predict each month as the typical (median) value for that calendar month.

    The test uses training months only. The next-month forecast uses all months.
    """
    time_index = pd.to_datetime(t2m.valid_time.values)
    df = pd.DataFrame(t2m.values, index=time_index, columns=["t2m"])

    train_size = int(len(df) * TRAIN_FRACTION)
    train = df.iloc[:train_size]
    test = df.iloc[train_size:]

    def monthly_band(data):
        """Median, lower and upper values for each calendar month."""
        return data.groupby(data.index.month)["t2m"].agg(
            median="median",
            lower=lambda x: x.quantile(alpha / 2),
            upper=lambda x: x.quantile(1 - alpha / 2),
        )

    # Test: use training months only
    monthly_stats = monthly_band(train)
    prediction = test.index.month.map(monthly_stats["median"])
    lower = test.index.month.map(monthly_stats["lower"])
    upper = test.index.month.map(monthly_stats["upper"])

    test_scores = save_test_results(output_path, "climatology_metrics.csv", "climatology_predictions.csv",
                                    test.index, test["t2m"], prediction, lower, upper)

    # Forecast next month: use all months
    monthly_stats_all = monthly_band(df)
    forecast_month = month_to_forecast(df.index)
    next_month = monthly_stats_all.loc[forecast_month.month]
    forecast = save_forecast(output_path, "climatology_forecast.csv", "Climatology", forecast_month,
                             next_month["median"], next_month["lower"], next_month["upper"])

    # Plot the test months
    plt.figure(figsize=(12, 5))
    plt.plot(train.index, train["t2m"], label="Training", alpha=0.5)
    plt.plot(test.index, test["t2m"], label="Observed", color="black")
    plt.plot(test.index, prediction, label="Climatology", linewidth=2)
    plt.fill_between(test.index, lower, upper, alpha=0.25)
    plt.xlabel("Year")
    plt.ylabel("Temperature (°C)")
    plt.title("Monthly Climatology Forecast")
    plt.grid(True)
    plt.legend()
    plt.savefig(output_path + "Climatology_prediction.png")
    plt.close()

    params = {"train_fraction": TRAIN_FRACTION, "alpha": alpha}
    artifacts = [output_path + f for f in ["climatology_metrics.csv", "climatology_predictions.csv",
                                           "climatology_forecast.csv", "Climatology_prediction.png"]]
    return result("climatology", params, test_scores, forecast, artifacts)


# Gradient boosting

def _gb_models(alpha):
    """One model for the prediction, and one each for the lower and upper edge of the band."""
    return (
        HistGradientBoostingRegressor(loss="squared_error", **GB_PARAMS),
        HistGradientBoostingRegressor(loss="quantile", quantile=alpha / 2, **GB_PARAMS),
        HistGradientBoostingRegressor(loss="quantile", quantile=1 - alpha / 2, **GB_PARAMS),
    )


def _fit_with_bands(X, y, alpha):
    """Fit the three models on the older months and check their errors on the
    most recent months to decide how much to widen the bands. Then refit the
    three models on all the months.

    Returns the refitted models and the two widening amounts
    (q_abs for split conformal, q_cqr for CQR)."""
    n_cal = int(len(X) * CALIBRATION_FRACTION)
    X_fit, X_cal = X.iloc[:-n_cal], X.iloc[-n_cal:]
    y_fit, y_cal = y.iloc[:-n_cal], y.iloc[-n_cal:]

    mean_m, lower_m, upper_m = (m.fit(X_fit, y_fit) for m in _gb_models(alpha))
    q_abs = conformal_q(np.abs(y_cal - mean_m.predict(X_cal)), alpha)
    q_cqr = conformal_q(
        np.maximum(lower_m.predict(X_cal) - y_cal, y_cal - upper_m.predict(X_cal)),
        alpha,
    )

    models = [m.fit(X, y) for m in _gb_models(alpha)]
    return models, q_abs, q_cqr


def _bands(mean_pred, lower_pred, upper_pred, q_abs, q_cqr):
    """The three types of band for the same prediction."""
    return {
        "quantile": (lower_pred, upper_pred),
        "split_conformal": (mean_pred - q_abs, mean_pred + q_abs),
        "cqr": (lower_pred - q_cqr, upper_pred + q_cqr),
    }


def gradient_boost(t2m, output_path, alpha=ALPHA, interval="cqr"):
    """Forecast next month's temperature with gradient boosting, with error bars.

    interval: which band goes in the forecast and predictions files:
      "cqr", "split_conformal" or "quantile".
    """
    df = pd.DataFrame({"valid_time": pd.to_datetime(t2m["valid_time"].values), "t2m": t2m.values})

    # Features: trend, season and the last 12 months
    month = df["valid_time"].dt.month
    df["trend"] = np.arange(len(df))
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    for lag in range(1, N_LAGS + 1):
        df[f"lag_{lag}"] = df["t2m"].shift(lag)
    feature_cols = ["trend", "month_cos", "month_sin"] + [f"lag_{lag}" for lag in range(1, N_LAGS + 1)]

    # Target: next month's temperature
    df["target"] = df["t2m"].shift(-1)
    df["target_date"] = df["valid_time"] + pd.offsets.MonthBegin(1)

    # The last row has no target yet, so it is used for the forecast
    forecast_month = month_to_forecast(df["valid_time"])
    X_forecast = df.tail(1)[feature_cols]

    df = df.dropna().reset_index(drop=True)
    X = df[feature_cols]
    y = df["target"]

    test_size = int(len(df) * (1 - TRAIN_FRACTION))
    X_train, X_test = X.iloc[:-test_size], X.iloc[-test_size:]
    y_train, y_test = y.iloc[:-test_size], y.iloc[-test_size:]

    # Test: the same steps as the forecast, using the training months only
    (test_mean_m, test_lower_m, test_upper_m), q_abs, q_cqr = _fit_with_bands(X_train, y_train, alpha)
    test_mean = test_mean_m.predict(X_test)
    test_bands = _bands(test_mean, test_lower_m.predict(X_test), test_upper_m.predict(X_test), q_abs, q_cqr)

    check_df = pd.DataFrame([
        {"method": name, **interval_check(y_test, lo, hi)} for name, (lo, hi) in test_bands.items()
    ])
    check_df["target_coverage"] = 1 - alpha
    check_df.to_csv(output_path + "gradient_boost_interval_check.csv", index=False)

    lower, upper = test_bands[interval]
    test_scores = save_test_results(output_path, "GradientBoost_metrics.csv", "gradient_boost_predictions.csv",
                                    df["target_date"].iloc[-test_size:].values, y_test, test_mean, lower, upper)

    # Forecast next month: use all months
    (final_mean, final_lower, final_upper), q_abs_all, q_cqr_all = _fit_with_bands(X, y, alpha)

    next_month_prediction = final_mean.predict(X_forecast)[0]
    forecast_bands = _bands(
        next_month_prediction,
        final_lower.predict(X_forecast)[0],
        final_upper.predict(X_forecast)[0],
        q_abs_all,
        q_cqr_all,
    )

    pd.DataFrame([
        {"method": name, "forecast_month": forecast_month.strftime("%Y-%m"), "prediction": next_month_prediction,
         "lower": lo, "upper": hi, "error_lower": next_month_prediction - lo, "error_upper": hi - next_month_prediction}
        for name, (lo, hi) in forecast_bands.items()
    ]).to_csv(output_path + "gradient_boost_forecast_bands.csv", index=False)

    next_month_lower, next_month_upper = forecast_bands[interval]
    if not next_month_lower <= next_month_prediction <= next_month_upper:
        print(f"Warning: the {interval} band ({next_month_lower:.2f} to {next_month_upper:.2f} °C) "
              f"does not contain the prediction {next_month_prediction:.2f} °C; widening it to include it.")
        next_month_lower = min(next_month_lower, next_month_prediction)
        next_month_upper = max(next_month_upper, next_month_prediction)

    forecast = save_forecast(output_path, "gradient_boost_forecast.csv", "Gradient Boosting", forecast_month,
                             next_month_prediction, next_month_lower, next_month_upper)

    params = {**GB_PARAMS, "n_lags": N_LAGS, "alpha": alpha, "interval": interval,
              "train_fraction": TRAIN_FRACTION, "calibration_fraction": CALIBRATION_FRACTION}
    artifacts = [output_path + f for f in ["GradientBoost_metrics.csv", "gradient_boost_predictions.csv",
                                           "gradient_boost_interval_check.csv", "gradient_boost_forecast_bands.csv",
                                           "gradient_boost_forecast.csv"]]
    return result("gradient_boost", params, test_scores, forecast, artifacts)


# SARIMA

def SARIMA(t2m, output_path, alpha=ALPHA):
    """Forecast next month's temperature with a seasonal ARIMA model."""
    df = pd.DataFrame({"valid_time": pd.to_datetime(t2m["valid_time"].values), "t2m": t2m.values})
    df = df.set_index("valid_time")
    forecast_month = month_to_forecast(df.index)
    y = df["t2m"].asfreq("MS")    # monthly dates, so the forecast gets a date

    train_size = int(len(y) * TRAIN_FRACTION)
    train = y.iloc[:train_size]
    test = y.iloc[train_size:]

    def fit_sarima(series):
        return SARIMAX(series, order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL_ORDER,
                       enforce_stationarity=False, enforce_invertibility=False).fit()

    # Test: fit on the training months, forecast all test months
    pred = fit_sarima(train).get_forecast(steps=len(test))
    pred_mean = pred.predicted_mean
    conf_int = pred.conf_int(alpha=alpha)
    lower = conf_int.iloc[:, 0]
    upper = conf_int.iloc[:, 1]

    test_scores = save_test_results(output_path, "SARIMA_metrics.csv", "SARIMA_predictions.csv",
                                    test.index, test, pred_mean, lower, upper)

    # Forecast next month: refit on all months
    next_pred = fit_sarima(y).get_forecast(steps=1)
    next_conf = next_pred.conf_int(alpha=alpha)
    forecast = save_forecast(output_path, "SARIMA_forecast.csv", "SARIMA", forecast_month,
                             next_pred.predicted_mean.iloc[0], next_conf.iloc[0, 0], next_conf.iloc[0, 1])

    # Plot the test months
    plt.figure(figsize=(12, 5))
    plt.plot(train.index, train, label="Training")
    plt.plot(test.index, test, label="Observed", color="black")
    plt.plot(test.index, pred_mean, label="SARIMA prediction")
    plt.fill_between(test.index, lower, upper, alpha=0.25)
    plt.legend()
    plt.grid(True)
    plt.ylabel("Temperature (°C)")
    plt.title("SARIMA One-Step Forecast")
    plt.savefig(output_path + "SARIMA_prediction.png")
    plt.close()

    params = {"order": str(SARIMA_ORDER), "seasonal_order": str(SARIMA_SEASONAL_ORDER),
              "train_fraction": TRAIN_FRACTION, "alpha": alpha}
    artifacts = [output_path + f for f in ["SARIMA_metrics.csv", "SARIMA_predictions.csv",
                                           "SARIMA_forecast.csv", "SARIMA_prediction.png"]]
    return result("sarima", params, test_scores, forecast, artifacts)
