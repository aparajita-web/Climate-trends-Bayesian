"""Warming trends and next-month temperature forecasts for cities, from ERA5 data.

Modules:
  download    - download and update the ERA5 monthly data from Copernicus CDS (needs an API key)
  openmeteo   - the same ERA5 data for any place from Open-Meteo (no key needed)
  load        - read the NetCDF files
  EDA_plot    - exploratory plots (PNG and interactive HTML)
  Model_A     - Bayesian warming trend
  Model_C_ML  - next-month forecasts: climatology, gradient boosting, SARIMA
  pipeline    - runs everything for one city and logs it to MLflow
"""

__version__ = "2.0.0"
