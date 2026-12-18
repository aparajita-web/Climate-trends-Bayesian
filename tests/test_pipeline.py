"""Tests for the whole pipeline and its MLflow logging (climate_trends.pipeline).

Each test runs in its own temporary folder with its own MLflow database, and
the ERA5 download is switched off, so nothing outside the folder changes.
"""

import os

import mlflow
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from climate_trends import openmeteo, pipeline

AREA = [49.0, 2.0, 48.5, 2.5]


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Run inside a temporary folder with a temporary MLflow database."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_tracking_uri(pipeline.TRACKING_URI)
    return tmp_path


def write_city(workdir, t2m_celsius, data_file="data/test.nc"):
    """Write a NetCDF file (kelvin, 2 x 2 grid) and a config file for a test city."""
    os.makedirs(workdir / "data", exist_ok=True)
    values = np.asarray(t2m_celsius)[:, None, None] * np.ones((1, 2, 2)) + 273.15
    xr.Dataset(
        {"t2m": (("valid_time", "latitude", "longitude"), values)},
        coords={"valid_time": t2m_celsius.valid_time.values, "latitude": [49.0, 48.5], "longitude": [2.0, 2.5]},
    ).to_netcdf(workdir / data_file)
    config = {"city": "Testville", "variable": "2m_temperature", "start_year": 2010,
              "end_year": 2022, "area": AREA, "output_path": data_file}
    config_path = workdir / "config_Testville.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return str(config_path)


def runs_by_name():
    runs = mlflow.search_runs(experiment_names=[pipeline.EXPERIMENT], output_format="list")
    return {run.info.run_name: run for run in runs}


def test_log_result_records_params_metrics_and_files(workdir):
    """
    One model's result dictionary must end up in a nested run.
    """
    artifact = workdir / "metrics.csv"
    artifact.write_text("Metric,Value\nRMSE,1.2\n")
    result = {"params": {"alpha": 0.05}, "metrics": {"test_rmse": 1.2}, "artifacts": [str(artifact)]}

    mlflow.set_experiment(pipeline.EXPERIMENT)
    with mlflow.start_run(run_name="parent"):
        pipeline.log_result("climatology", result)

    run = runs_by_name()["climatology"]
    assert run.data.params == {"alpha": "0.05"}
    assert run.data.metrics == {"test_rmse": 1.2}
    assert [a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id)] == ["metrics.csv"]


def test_failed_run_records_the_error(workdir):
    """
    A config pointing to a missing data file must fail, and the MLflow run
    must say why.
    """
    config = {"city": "Nowhere", "variable": "2m_temperature", "start_year": 2010,
              "end_year": 2022, "area": AREA, "output_path": "data/missing.nc"}
    (workdir / "config_Nowhere.yaml").write_text(yaml.safe_dump(config))

    with pytest.raises(FileNotFoundError):
        pipeline.main(str(workdir / "config_Nowhere.yaml"))

    run = next(r for name, r in runs_by_name().items() if name.startswith("Nowhere"))
    assert run.info.status == "FAILED"
    assert run.data.tags["error"].startswith("FileNotFoundError")


def test_data_info_reports_missing_months(workdir, make_monthly_t2m):
    """
    One month missing out of 24 must give 23 observations and 95.83% completeness,
    and the file must record today's date as the update date.
    """
    t2m = make_monthly_t2m(n_years=2).drop_isel(valid_time=10)

    pipeline.save_data_info(t2m, "Testville", "2m_temperature", 48.75, 2.25, str(workdir) + "/")

    info = pd.read_csv(workdir / "data_info.csv").set_index("Specification")["Value"]
    assert info["Total Observations"] == "23"
    assert info["Missing Months"] == "1"
    assert info["Data Completeness"] == "95.83%"
    assert info["Last Updated"] == str(pd.Timestamp.now().date())


@pytest.mark.slow
def test_full_pipeline_writes_outputs_and_logs_runs(workdir, make_monthly_t2m, short_mcmc, monkeypatch):
    """
    Run everything on 12 years of simulated data (from 1975, because the EDA
    anomaly plot uses a 1950-1980 baseline): every file the app reads must
    exist, and MLflow must hold the city run with five model runs.
    """
    monkeypatch.setattr(pipeline, "update_era5", lambda **kwargs: None)
    config_path = write_city(workdir, make_monthly_t2m(n_years=12, start="1975-01-01"))

    pipeline.main(config_path)

    out = workdir / "output" / "Testville"
    for name in ["dataset.csv", "data_info.csv", "warming_trend_per_decade.csv", "forecast_next_month.csv",
                 "climatology_forecast.csv", "gradient_boost_forecast.csv", "SARIMA_forecast.csv",
                 "ModelA_average_tempposterior_values.csv", "ModelA_max_temprhat.csv", "raw_monthly.html"]:
        assert (out / name).exists(), name

    forecast = pd.read_csv(out / "forecast_next_month.csv")
    assert list(forecast.columns) == ["Forecast_Month", "Climatology", "Gradient_Boost", "SARIMA"]
    assert forecast.loc[0, "Forecast_Month"] == "1987-01"

    runs = runs_by_name()
    city_run = next(r for name, r in runs.items() if name.startswith("Testville"))
    assert city_run.info.status == "FINISHED"
    assert {"bayes_annual_mean", "bayes_warmest_month", "climatology", "gradient_boost", "sarima"} <= set(runs)
    assert "data_sha256" in city_run.data.tags


# ==========================================================
# COMMAND LINE AND THE COORDINATES ROUTE
# ==========================================================

@pytest.fixture
def calls(monkeypatch):
    """Record what the command line would run, without running it."""
    record = []
    monkeypatch.setattr(pipeline, "main", lambda name: record.append(("main", name)))
    monkeypatch.setattr(pipeline, "run", lambda config, name: record.append(("run", config)))
    return record


def test_cli_with_config_name_uses_the_config(calls):
    pipeline.cli(["config_Paris"])

    assert calls == [("main", "config_Paris")]


def test_cli_with_coordinates_uses_open_meteo(calls):
    pipeline.cli(["--city", "Lyon", "--lat", "45.76", "--lon", "4.84"])

    config = calls[0][1]
    assert config["source"] == "openmeteo"
    assert config["area"] == [45.76, 4.84, 45.76, 4.84]
    assert config["output_path"] == "data/raw/openmeteo_lyon_t2m.nc"


@pytest.mark.parametrize("argv", [
    [],                                                     # nothing given
    ["--city", "Lyon", "--lat", "45.76"],                   # longitude missing
    ["--city", "Lyon", "--lat", "95", "--lon", "4.84"],     # latitude out of range
    ["config_Paris", "--city", "Lyon", "--lat", "45.76", "--lon", "4.84"],   # both ways at once
])
def test_cli_rejects_incomplete_or_wrong_input(calls, argv):
    with pytest.raises(SystemExit):
        pipeline.cli(argv)
    assert calls == []


def test_existing_city_configs_still_use_cds():
    """
    The repository's cities have no 'source' key, so they keep the Copernicus CDS data.
    """
    for city in ["Paris", "Berlin", "Hanoi", "Kolkata"]:
        with open(f"config/config_{city}.yaml") as f:
            assert yaml.safe_load(f).get("source", "cds") == "cds"


@pytest.mark.slow
def test_pipeline_for_new_place_by_coordinates(workdir, short_mcmc, monkeypatch):
    """
    A new place given only by coordinates: data come from the (fake) Open-Meteo
    service, the CDS update is never called, and the usual outputs are written.
    """
    def fake_request(params):
        dates = pd.date_range(params["start_date"], params["end_date"], freq="D")
        values = 12 + 8 * np.sin(2 * np.pi * (dates.dayofyear - 100) / 365) + 0.00008 * np.arange(len(dates))
        return {"latitude": 45.75, "longitude": 4.75,
                "daily": {"time": [f"{d:%Y-%m-%d}" for d in dates], "temperature_2m_mean": list(values)}}

    def no_cds(**kwargs):
        raise AssertionError("the CDS download must not be used for a place given by coordinates")

    monkeypatch.setattr(openmeteo, "request_json", fake_request)
    monkeypatch.setattr(pipeline, "update_era5", no_cds)

    pipeline.run(pipeline.location_config("Lyon", 45.76, 4.84), "Lyon")

    out = workdir / "output" / "Lyon"
    assert (workdir / "data" / "raw" / "openmeteo_lyon_t2m.nc").exists()
    for name in ["forecast_next_month.csv", "warming_trend_per_decade.csv", "data_info.csv"]:
        assert (out / name).exists(), name
    city_run = next(r for name, r in runs_by_name().items() if name.startswith("Lyon"))
    assert city_run.data.tags["data_source"] == "ERA5 via Open-Meteo"
