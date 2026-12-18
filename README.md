# Temperature Warming Trend Analysis

[![CI](https://github.com/aparajita-web/Climate-trends-Bayesian/actions/workflows/ci.yml/badge.svg)](https://github.com/aparajita-web/Climate-trends-Bayesian/actions/workflows/ci.yml)
[![Monthly update](https://github.com/aparajita-web/Climate-trends-Bayesian/actions/workflows/monthly-update.yml/badge.svg)](https://github.com/aparajita-web/Climate-trends-Bayesian/actions/workflows/monthly-update.yml)

A Python package for analysing long-term urban warming trends using ERA5 temperature data. A Bayesian model estimates the warming trend, and three models (climatology, gradient boosting, SARIMA) forecast next month's temperature.

## Overview

This project estimates warming trends for individual cities using historical temperature records from 1950 to the latest available month from the ERA5 reanalysis dataset. Given the geographic coordinates of a city, the workflow automatically retrieves the corresponding temperature data, performs exploratory data analysis, and fits statistical models to quantify long-term warming trends and their uncertainties.

The main goal is not only to estimate a warming rate, but also to provide robust uncertainty estimates.

## Workflow

The analysis consists of four main steps:

### 1. Data Acquisition

Temperature data are extracted from ERA5 at the specified city coordinates. Annual mean temperatures are computed from the monthly data to create a long-term temperature time series.

### 2. Exploratory Data Analysis

The time series is explored through visualisation and descriptive statistics, including:

* Annual temperature evolution
* Distribution of temperatures
* STL decomposition to separate seasonality
* Preliminary trend inspection

### 3. Bayesian Trend Estimation

A Bayesian parametric model is fitted to the temperature time series to estimate:

* Long-term warming trend
* Model parameters and uncertainties
* Credible intervals for the warming rate

The model uses an AR(1) residual structure to account for temporal correlation in the temperature time series.

Posterior distributions are sampled using Markov Chain Monte Carlo (MCMC) methods, providing a probabilistic estimate of the warming signal.

### 4. Next-Month Temperature Forecasting

The project predicts the next month's mean 2 m air temperature using three approaches:

* **Climatology** — a historical monthly baseline
* **SARIMA** — a seasonal autoregressive time-series model
* **Gradient Boosting** — a machine-learning model using lagged and seasonal information

Model performance is evaluated on held-out historical months using metrics such as MAE, RMSE and R².

## Models

### Bayesian Trend Model

The long-term warming analysis uses a Bayesian parametric model with correlated residuals. MCMC sampling is used to estimate posterior distributions for the model parameters and quantify uncertainty in the inferred warming trend.

### Climatology

The climatological forecast provides a baseline estimate based on historical monthly temperatures.

### SARIMA

A seasonal autoregressive integrated moving-average model is used to capture temporal dependence and seasonal structure in the monthly temperature series.

### Gradient Boosting

A gradient-boosting machine-learning model is used for next-month forecasting using temporal, lagged and seasonal features.

## Outputs

For each city, the workflow generates processed temperature data, exploratory plots, Bayesian posterior results, warming-trend estimates, model evaluation metrics, and next-month forecasts.

Results are stored in city-specific output directories and can be directly used by the Streamlit dashboard.

## Streamlit Dashboard

The project includes an interactive Streamlit dashboard for exploring the temperature record, visualising warming trends, comparing forecasting models, and displaying the next-month temperature prediction together with uncertainty information.

The dashboard currently supports:

* Paris
* Berlin
* Kolkata
* Hanoi

Run it locally with `streamlit run run_app.py`. A link such as `?city=Hanoi` opens a given city.

## Example Application

The workflow can be applied to any city or region for which geographic coordinates are available in a YAML configuration file.

### Any place, no account needed

After `pip install climate-trends-bayesian`, run it for any place by its coordinates:

```bash
climate-trends --city Lyon --lat 45.76 --lon 4.84
```

The first run downloads the monthly ERA5 history from January 1950 from the free
[Open-Meteo](https://open-meteo.com) historical API (no account or API key), then fits the
warming trend and forecasts next month. Later runs download only the new months.
The data is the same ERA5 reanalysis as the Copernicus Climate Data Store: for the four
repository cities, all 919 monthly values (1950 to July 2026) agree to within 0.03 °C,
typically 0.004 °C, and give the same warming trends (nearest grid cell, no height correction). Open-Meteo's free API is for non-commercial use; data under CC BY 4.0,
"Weather data by Open-Meteo.com".

### Repository cities (Copernicus CDS)

The cities in `config/` keep using the official Copernicus CDS files (needs a CDS API key):

```bash
climate-trends config_Paris      # installed command
python main.py config_Paris      # same thing
```

Outputs go to `output/<City>/`, and the run is logged to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

## Libraries

The project uses:

* Python
* NumPy
* pandas
* SciPy
* xarray
* statsmodels
* scikit-learn
* emcee
* ArviZ
* Plotly
* Streamlit

The workflow is configuration-driven, with city-specific geographic coordinates and analysis settings defined through YAML configuration files.

## Installation

Python 3.11 or newer.

```bash
git clone https://github.com/aparajita-web/Climate-trends-Bayesian.git
cd Climate-trends-Bayesian
pip install -e ".[dev]"        # package, command-line tool and test tools
pip install -e ".[app]"        # optional: Streamlit dashboard
```

Or, once released, from PyPI: `pip install climate-trends-bayesian`.

ERA5 data acquisition requires access to the Copernicus Climate Data Store (CDS) API and the corresponding API credentials
(`~/.cdsapirc`, or the `CDSAPI_URL` and `CDSAPI_KEY` environment variables).

## Testing

```bash
make test        # all 69 tests, about 1.5 minutes
make test-fast   # skips the tests marked slow (MCMC sampler, full pipeline)
make test-online # calls the real Open-Meteo service (not part of make test)
make coverage    # all tests with a coverage report
```

The tests check that:

* the Bayesian likelihood matches scipy, and the sampler recovers a known trend from simulated data and agrees with GLSAR;
* forecasts are dated by the month they predict and never use later months;
* the 95% error bars cover about 95% of test months on simulated data;
* the ERA5 update adds only missing months (with a fake CDS client, no internet needed);
* the Open-Meteo download keeps only complete months, adds only new ones, retries when rate-limited, and writes files the pipeline reads like CDS files;
* the command line accepts a config name or coordinates, and rejects incomplete or impossible input;
* the pipeline writes every file the dashboard reads, and MLflow records each model run and any failure.

## Automation (CI/CD)

Three GitHub Actions workflows in `.github/workflows/`:

| Workflow | When | What it does |
|---|---|---|
| `ci.yml` | every push to `main` and every pull request | lint (ruff), all tests on Python 3.11–3.13, build the package |
| `release.yml` | a version tag such as `v2.0.0` | checks the tag matches the package version, tests, builds, publishes to PyPI, creates a GitHub release |
| `monthly-update.yml` | 06:00 UTC on the 8th of each month, or by hand | downloads the new ERA5 months, reruns trends and forecasts for each city, commits the new data and outputs; the dashboard then shows the new forecast |
| `source-check.yml` | every Monday, or by hand | asks the real Open-Meteo service for one year of Paris data and checks it still matches the stored CDS data |

One-time setup on GitHub:

* **Monthly update:** add the repository secret `CDSAPI_KEY` (Settings → Secrets and variables → Actions).
* **PyPI release:** on pypi.org, add a trusted publisher for this repository with workflow `release.yml` and environment `pypi`, and create the environment `pypi` in the repository settings.

To release a new version: set `__version__` in `src/climate_trends/__init__.py`, update `CHANGELOG.md`, then `git tag v2.0.0 && git push origin v2.0.0`.

## Repository Structure

```text
Climate-trends-Bayesian/
│
├── src/climate_trends/   Package: download, models, plots, pipeline
├── config/              One YAML file per city
├── notebooks/           Analysis notebooks
├── data/                Input and processed data
├── output/              City-specific analysis and forecasting results
├── app/                 Streamlit dashboard
├── tests/               pytest test suite
└── .github/workflows/   CI, release and monthly update
```

## References

* Castilla Valdez et al. (2026) — *Long-Term Performance Assessment of Statistical and Machine Learning Models for Temperature Forecasting in Gulf of Mexico and Atlantic-Transition Coastal Cities*
* Dashboard inspiration: https://dashboard.theclimatebrink.com/#global

