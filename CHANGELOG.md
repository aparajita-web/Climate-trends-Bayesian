# Changelog

## 2.0.0 (unreleased)

### Added
- Installable package `climate-trends-bayesian` with the command `climate-trends <config>`.
- Any place by coordinates with no account: `climate-trends --city Lyon --lat 45.76 --lon 4.84`
  downloads ERA5 from Open-Meteo (new module `climate_trends.openmeteo`). The repository cities
  keep the Copernicus CDS data.
- Weekly workflow `source-check.yml` and `pytest -m online`: checks Open-Meteo still matches the CDS data.
- Conformal (CQR) error bars for gradient boosting; interval coverage in every metrics file.
- Bayesian model: prior-sensitivity check, 95% intervals, posterior predictive check plot.
- MLflow: one nested run per model with its settings, test scores, forecast and files;
  config, package versions and a hash of the data on the city run; errors recorded on failed runs.
- Test suite (70 tests): likelihood against scipy, trend recovery on simulated data,
  no use of future months, error-bar coverage, ERA5 update with a fake CDS client, full pipeline.
- GitHub Actions: CI on Python 3.11–3.13, release to PyPI on version tags, monthly automatic update.

### Changed
- Next-month forecasts are refitted on all months; test predictions are dated by the month predicted.
- Bayesian trend: trend prior widened from N(0, 0.3) to N(0, 2) (the old one pulled European trends down by 4–20%),
  persistence prior from N(0, 0.3) to N(0, 0.5), complete years only, fixed random seed, R-hat and ESS after burn-in.
- `main.py` is now a thin wrapper around `climate_trends.pipeline`.

### Fixed
- Data completeness in `data_info.csv` showed 1.00% instead of 100%.
- Corner plot file name (`corner_plot.png`).
