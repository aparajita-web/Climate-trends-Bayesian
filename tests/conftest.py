"""Shared test data for all test files.

pytest loads this file automatically: every fixture defined here can be used
in any test by naming it as an argument.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_trends import Model_A


def monthly_t2m(n_years=12, start="2010-01-01", trend_per_decade=0.3, noise_sd=0.5, seed=0):
    """Synthetic monthly temperature (°C) with a seasonal cycle, a trend and noise."""
    dates = pd.date_range(start, periods=12 * n_years, freq="MS")
    rng = np.random.default_rng(seed)
    years = np.arange(len(dates)) / 12
    values = (12 + 8 * np.sin(2 * np.pi * (dates.month - 4) / 12)
              + trend_per_decade / 10 * years
              + noise_sd * rng.standard_normal(len(dates)))
    return xr.DataArray(values, coords={"valid_time": dates}, dims=["valid_time"], name="t2m")


def ar1_trend_series(years, trend_per_decade, phi, sigma, seed):
    """Yearly values: a straight line plus AR(1) noise."""
    rng = np.random.default_rng(seed)
    r = np.empty(len(years))
    r[0] = rng.normal(0, sigma / np.sqrt(1 - phi ** 2))
    for j in range(1, len(years)):
        r[j] = phi * r[j - 1] + rng.normal(0, sigma)
    return 10 + trend_per_decade / 10 * (years - years.mean()) + r


@pytest.fixture(scope="session")
def make_monthly_t2m():
    """Factory: call make_monthly_t2m(n_years=..., noise_sd=...) inside a test."""
    return monthly_t2m


@pytest.fixture(scope="session")
def make_ar1_series():
    """Factory: call make_ar1_series(years, trend_per_decade, phi, sigma, seed) inside a test."""
    return ar1_trend_series


@pytest.fixture
def out_dir(tmp_path):
    """Empty output folder for one test, as a string ending in '/'."""
    return str(tmp_path) + "/"


@pytest.fixture
def short_mcmc(monkeypatch):
    """Run the sampler with short chains so the tests stay fast."""
    monkeypatch.setattr(Model_A, "N_STEPS", 1500)
    monkeypatch.setattr(Model_A, "BURN_IN", 500)
