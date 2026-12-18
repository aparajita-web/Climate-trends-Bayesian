"""Run the whole climate-trend pipeline for one city.

Two ways to run it:
  climate-trends config_Paris
      Cities set up in config/<name>.yaml (or a .yaml path). The repository's
      cities use the Copernicus CDS (needs a CDS API key).
  climate-trends --city Lyon --lat 45.76 --lon 4.84
      Any place, by coordinates. Uses ERA5 from Open-Meteo: no account or key.

It updates the ERA5 data, and then:
  1. saves the monthly dataset and the EDA plots,
  2. fits the Bayesian warming trend to the annual mean and the warmest month,
  3. forecasts next month's temperature with climatology, gradient boosting and SARIMA,
  4. saves a description of the data.
All outputs go to output/<City>/. Everything is logged to MLflow: one run per
city with one nested run per model. If a step fails, the error is saved on the run.
"""

import argparse
import hashlib
import os
import traceback
from importlib.metadata import version

import mlflow
import pandas as pd
import yaml

from climate_trends import EDA_plot as eda
from climate_trends import Model_A as modA
from climate_trends import Model_C_ML as modC
from climate_trends import load as ld
from climate_trends.download import update_era5
from climate_trends.openmeteo import update_openmeteo, ATTRIBUTION


# Settings
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT = "Climate_Trends"
PACKAGES = ["numpy", "pandas", "scikit-learn", "statsmodels", "emcee", "arviz", "mlflow"]

# EDA plots: file name, static PNG function, interactive HTML function
EDA_PLOTS = [
    ("raw_monthly", eda.plot_raw_monthly, eda.plot_raw_monthly_int),
    ("yearly_average", eda.plot_yearly_trend, eda.plot_yearly_trend_int),
    ("anomaly_yearly", eda.plot_anomaly_trend, eda.plot_anomaly_trend_int),
    ("stl_decomposition", eda.plot_stl_decomposition, eda.plot_stl_decomposition_int),
]


def file_hash(path):
    """SHA-256 of a file, to record which version of the data a run used."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def log_result(run_name, result):
    """Log one model's params, metrics and files in a nested MLflow run."""
    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.log_params(result["params"])
        mlflow.log_metrics({k: float(v) for k, v in result["metrics"].items()})
        for path in result["artifacts"]:
            mlflow.log_artifact(path)


def save_data_info(t2m, city, variable, latitude, longitude, dir_name):
    """Save the data period, train/test split, missing months and the run date to data_info.csv."""
    dates = pd.to_datetime(t2m["valid_time"].values)
    n_observations = len(dates)
    train_size = int(n_observations * modC.TRAIN_FRACTION)

    expected_dates = pd.date_range(start=dates.min(), end=dates.max(), freq="MS")
    n_missing_months = len(expected_dates.difference(dates))
    data_completeness = f"{(1 - n_missing_months / len(expected_dates)) * 100:.2f}%"

    pd.DataFrame({
        "Specification": ["City", "Variable", "Latitude", "Longitude", "Data Start", "Data End",
                          "Training Start", "Training End", "Testing Start", "Testing End",
                          "Total Observations", "Training Observations", "Testing Observations",
                          "Frequency", "Missing Months", "Data Completeness", "Last Updated"],
        "Value": [city, variable, latitude, longitude, str(dates[0].date()), str(dates[-1].date()),
                  str(dates[0].date()), str(dates[train_size - 1].date()),
                  str(dates[train_size].date()), str(dates[-1].date()),
                  n_observations, train_size, n_observations - train_size,
                  "Monthly", n_missing_months, data_completeness, str(pd.Timestamp.now().date())],
    }).to_csv(dir_name + "data_info.csv", index=False)
    print(f"Data completeness: {data_completeness}, saved to {dir_name}data_info.csv")


def location_config(city, latitude, longitude):
    """Settings for any place given by coordinates, using Open-Meteo for the data."""
    file_name = "".join(c if c.isalnum() else "_" for c in city.strip().lower())
    return {
        "city": city.strip(),
        "variable": "2m_temperature",
        "start_year": 1950,
        "end_year": pd.Timestamp.today().year,
        "area": [latitude, longitude, latitude, longitude],
        "output_path": f"data/raw/openmeteo_{file_name}_t2m.nc",
        "source": "openmeteo",
    }


def main(config_name):
    """Run the pipeline for a city set up in config/<config_name>.yaml (or a .yaml path)."""
    config_path = config_name if config_name.endswith(".yaml") else f"config/{config_name}.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    run(config, config_name)


def run(config, config_name):
    """Run every step for one city, described by a config dictionary."""
    source = config.get("source", "cds")
    city = config["city"]
    variable = config["variable"]
    data_file = config["output_path"]
    north, west, south, east = config["area"]
    latitude = (north + south) / 2
    longitude = (west + east) / 2

    dir_name = f"output/{city}/"
    os.makedirs(dir_name, exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=f"{city}_{pd.Timestamp.now():%Y%m%d_%H%M%S}"):
        mlflow.log_params({**config, "config": config_name, "latitude": latitude, "longitude": longitude})
        mlflow.log_params({f"version_{p}": version(p) for p in PACKAGES})
        mlflow.set_tags({"project": "Climate Trends Bayesian",
                         "data_source": "ERA5 via Open-Meteo" if source == "openmeteo" else "ERA5 (Copernicus CDS)",
                         "trend_model": "Bayesian", "forecast_models": "Climatology, Gradient Boosting, SARIMA"})

        try:
            # Update and read the ERA5 data
            print("---- Checking ERA5 data ----")
            if source == "openmeteo":
                update_openmeteo(latitude, longitude, data_file)
            else:
                update_era5(variable=variable, area=config["area"], output_path=data_file)

            print("---- Loading ERA5 data ----")
            t2m_p = ld.load_single_file(data_file)["t2m"].sel(
                latitude=latitude, longitude=longitude, method="nearest") - 273.15    # K -> °C

            dates = pd.to_datetime(t2m_p["valid_time"].values)
            forecast_month = modC.month_to_forecast(dates)
            mlflow.log_params({"data_start": str(dates[0].date()), "data_end": str(dates[-1].date()),
                               "forecast_month": f"{forecast_month:%Y-%m}", "n_months": len(dates)})
            mlflow.set_tag("data_sha256", file_hash(data_file))

            dataset_df = pd.DataFrame({"date": dates, "actual": t2m_p.values})
            dataset_df["year"] = dataset_df["date"].dt.year
            dataset_df["month"] = dataset_df["date"].dt.month
            dataset_df.to_csv(dir_name + "dataset.csv", index=False)

            # EDA plots
            print("---- Starting EDA ----")
            for name, plot_png, plot_html in EDA_PLOTS:
                plot_png(t2m_p, f"{dir_name}{name}.png")
                plot_html(t2m_p, f"{dir_name}{name}.html")
                mlflow.log_artifact(f"{dir_name}{name}.png", artifact_path="eda")
                mlflow.log_artifact(f"{dir_name}{name}.html", artifact_path="eda_interactive")

            # Bayesian warming trend: annual mean and warmest month
            print("---- Starting Bayesian trend analysis ----")
            yearly = modA.yearly_series(t2m_p)
            mean_result = modA.run_Bayesian(yearly.index, yearly["annual_mean"], dir_name, "ModelA_average_temp")
            warmest_result = modA.run_Bayesian(yearly.index, yearly["warmest_month"], dir_name, "ModelA_max_temp")
            log_result("bayes_annual_mean", mean_result)
            log_result("bayes_warmest_month", warmest_result)

            mean_m, warmest_m = mean_result["metrics"], warmest_result["metrics"]
            pd.DataFrame({
                "Average_Trend": [mean_m["trend_C_per_decade"]],
                "Average_Minus_Error": [mean_m["trend_minus_error"]],
                "Average_Plus_Error": [mean_m["trend_plus_error"]],
                "Extreme_Trend": [warmest_m["trend_C_per_decade"]],
                "Extreme_Minus_Error": [warmest_m["trend_minus_error"]],
                "Extreme_Plus_Error": [warmest_m["trend_plus_error"]],
            }).to_csv(dir_name + "warming_trend_per_decade.csv", index=False)
            mlflow.log_artifact(dir_name + "warming_trend_per_decade.csv", artifact_path="trend_analysis")

            # Forecast next month
            print("---- Predicting next month temperature ----")
            forecasts = {}
            for name, model in [("climatology", modC.climatology),
                                ("gradient_boost", modC.gradient_boost),
                                ("sarima", modC.SARIMA)]:
                result = model(t2m_p, dir_name)
                log_result(name, result)
                forecasts[name] = result["metrics"]["next_month"]

            forecast_df = pd.DataFrame({
                "Forecast_Month": [f"{forecast_month:%Y-%m}"],
                "Climatology": [forecasts["climatology"]],
                "Gradient_Boost": [forecasts["gradient_boost"]],
                "SARIMA": [forecasts["sarima"]],
            })
            forecast_df.to_csv(dir_name + "forecast_next_month.csv", index=False)
            mlflow.log_artifact(dir_name + "forecast_next_month.csv", artifact_path="forecast")

            # Describe the data
            save_data_info(t2m_p, city, variable, latitude, longitude, dir_name)
            mlflow.log_artifact(dir_name + "data_info.csv", artifact_path="data")
            mlflow.log_artifact(dir_name + "dataset.csv", artifact_path="data")

        except Exception as error:
            mlflow.set_tag("error", f"{type(error).__name__}: {error}"[:500])
            mlflow.log_text(traceback.format_exc(), "error_traceback.txt")
            raise

        print(f"\n---- Results for {city} ----")
        print(f"Warming trend since {yearly.index[0]}: {mean_m['trend_C_per_decade']:.2f} °C per decade "
              f"(95% range {mean_m['trend_lower_95']:.2f} to {mean_m['trend_upper_95']:.2f})")
        print(f"Forecast for {forecast_month:%B %Y}:")
        print(forecast_df.drop(columns="Forecast_Month").round(1).to_string(index=False))
        print(f"All files are in {dir_name}. MLflow run ID: {mlflow.active_run().info.run_id}")
        if source == "openmeteo":
            print(ATTRIBUTION)


def cli(argv=None):
    """Command-line entry point: climate-trends <config>, or climate-trends --city ... --lat ... --lon ..."""
    parser = argparse.ArgumentParser(
        description="Warming trend and next-month temperature forecast for one city",
        epilog="Example: climate-trends --city Lyon --lat 45.76 --lon 4.84")
    parser.add_argument("config", nargs="?",
                        help="Config name in config/ without .yaml (e.g. config_Paris), or a path to a .yaml file")
    parser.add_argument("--city", help="Name of the place (used for the output folder)")
    parser.add_argument("--lat", type=float, help="Latitude in degrees north (-90 to 90)")
    parser.add_argument("--lon", type=float, help="Longitude in degrees east (-180 to 180)")
    args = parser.parse_args(argv)

    by_location = args.city is not None or args.lat is not None or args.lon is not None
    if args.config and not by_location:
        main(args.config)
    elif by_location and not args.config:
        if args.city is None or args.lat is None or args.lon is None:
            parser.error("--city, --lat and --lon are all needed")
        if not (-90 <= args.lat <= 90 and -180 <= args.lon <= 180):
            parser.error("latitude must be between -90 and 90, longitude between -180 and 180")
        run(location_config(args.city, args.lat, args.lon), f"{args.city} ({args.lat}, {args.lon})")
    else:
        parser.error("give either a config name, or --city, --lat and --lon")


if __name__ == "__main__":
    cli()
