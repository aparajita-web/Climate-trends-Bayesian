"""Tests for the Bayesian trend model (climate_trends.Model_A).

Fast tests check the formulas (model, prior, likelihood) and the yearly series.
Tests marked slow run the sampler on simulated data with a known trend.
"""

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import stats
from statsmodels.regression.linear_model import GLSAR
import statsmodels.api as sm

from climate_trends import Model_A
from climate_trends.Model_A import (
    climate_model, log_prior, log_likelihood, log_probability, yearly_series,
    run_Bayesian, sample_posterior, PRIOR_SD, WIDE_PRIOR_SD,
)



# ==========================================================
# FIXTURES
# ==========================================================

@pytest.fixture
def theta():
    """
    Valid parameter vector for Model A:

    beta0 = intercept
    beta1 = trend
    psi   = AR(1) parameter before tanh transformation
    sigma = noise standard deviation
    """
    return np.array([10.0, 0.2, 0.3, 1.0])


@pytest.fixture
def time():
    """
    Small standardized time array for testing.
    """
    return np.array([0.0, 1.0, 2.0, 3.0])


@pytest.fixture
def temperature_data():
    """
    Small synthetic temperature dataset.
    """
    return np.array([10.1, 10.4, 10.2, 10.7])


# ==========================================================
# CLIMATE MODEL TESTS
# ==========================================================

def test_climate_model_returns_expected_linear_trend(theta, time):
    """
    Check that climate_model() returns:

        beta0 + beta1 * t
    """

    result = climate_model(theta, time)

    expected = theta[0] + theta[1] * time

    np.testing.assert_allclose(result, expected)


def test_climate_model_output_shape(theta, time):
    """
    Check that the model output has the same shape as the
    input time array.
    """

    result = climate_model(theta, time)

    assert result.shape == time.shape


# ==========================================================
# PRIOR TESTS
# ==========================================================

def test_log_prior_rejects_non_positive_sigma(theta):
    """
    sigma must be strictly positive.
    """

    theta_invalid = theta.copy()
    theta_invalid[3] = 0.0

    assert log_prior(theta_invalid) == -np.inf


@pytest.mark.parametrize("sigma", [-1.0, 0.0])
def test_log_prior_rejects_invalid_sigma_values(theta, sigma):
    """
    Check that both negative and zero sigma values are rejected.
    """

    theta_invalid = theta.copy()
    theta_invalid[3] = sigma

    assert log_prior(theta_invalid) == -np.inf


def test_log_prior_returns_finite_value_for_valid_parameters(theta):
    """
    A valid parameter vector should produce a finite log prior.
    """

    result = log_prior(theta)

    assert np.isfinite(result)


# ==========================================================
# LIKELIHOOD TESTS
# ==========================================================

def test_log_likelihood_returns_finite_value(
    theta,
    time,
    temperature_data,
):
    """
    Check that the AR(1) log-likelihood returns a finite value
    for valid parameters and data.
    """

    result = log_likelihood(
        theta,
        time,
        temperature_data,
    )

    assert np.isfinite(result)


def test_log_likelihood_changes_with_sigma(
    theta,
    time,
    temperature_data,
):
    """
    Changing sigma should change the likelihood because sigma
    controls the assumed residual noise level.
    """

    theta_sigma_1 = theta.copy()
    theta_sigma_1[3] = 1.0

    theta_sigma_2 = theta.copy()
    theta_sigma_2[3] = 2.0

    likelihood_1 = log_likelihood(
        theta_sigma_1,
        time,
        temperature_data,
    )

    likelihood_2 = log_likelihood(
        theta_sigma_2,
        time,
        temperature_data,
    )

    assert likelihood_1 != likelihood_2


# ==========================================================
# POSTERIOR TEST
# ==========================================================

def test_log_probability_combines_prior_and_likelihood(
    theta,
    time,
    temperature_data,
):
    """
    Check that:

        log_probability =
            log_prior + log_likelihood

    for valid parameters.
    """

    prior = log_prior(theta)

    likelihood = log_likelihood(
        theta,
        time,
        temperature_data,
    )

    posterior = log_probability(
        theta,
        time,
        temperature_data,
    )

    expected = prior + likelihood

    np.testing.assert_allclose(
        posterior,
        expected,
    )



# ==========================================================
# YEARLY SERIES TEST
# ==========================================================

def test_yearly_series_drops_incomplete_year():
    """
    Four full years plus 5 months: the unfinished last year must be left out,
    and the warmest month must be the highest monthly value of each year.
    """
    dates = pd.date_range("2000-01-01", periods=53, freq="MS")
    values = 10 + 8 * np.sin(2 * np.pi * (dates.month - 4) / 12) + 0.1 * np.arange(53)
    t2m = xr.DataArray(values, coords={"valid_time": dates}, dims=["valid_time"])

    result = yearly_series(t2m)

    assert list(result.index) == [2000, 2001, 2002, 2003]
    assert result.loc[2001, "warmest_month"] == values[12:24].max()


# ==========================================================
# LIKELIHOOD AGAINST SCIPY
# ==========================================================

def test_log_likelihood_matches_scipy_without_correlation(theta, time, temperature_data):
    """
    With psi = 0 (so phi = 0) the likelihood is a plain Gaussian on the
    residuals of years 2..n.
    """
    theta_no_ar = theta.copy()
    theta_no_ar[2] = 0.0
    residuals = temperature_data - climate_model(theta_no_ar, time)

    expected = stats.norm.logpdf(residuals[1:], loc=0, scale=theta_no_ar[3]).sum()

    assert log_likelihood(theta_no_ar, time, temperature_data) == pytest.approx(expected)


def test_log_likelihood_matches_scipy_with_correlation(theta, time, temperature_data):
    """
    With phi = tanh(psi), each residual minus phi times the previous one
    must follow a Gaussian with standard deviation sigma.
    """
    phi = np.tanh(theta[2])
    r = temperature_data - climate_model(theta, time)

    expected = stats.norm.logpdf(r[1:] - phi * r[:-1], loc=0, scale=theta[3]).sum()

    assert log_likelihood(theta, time, temperature_data) == pytest.approx(expected)


# ==========================================================
# PRIOR SHAPE
# ==========================================================

def test_trend_prior_is_symmetric(theta):
    """
    The prior must not favour warming over cooling.
    """
    cooling = theta.copy()
    cooling[1] = -theta[1]

    assert log_prior(theta) == pytest.approx(log_prior(cooling))


@pytest.mark.parametrize("trend", [0.5, 2.0, 5.0])
def test_wide_prior_penalises_large_trends_less(theta, trend):
    """
    The wider prior used in the sensitivity check must penalise any trend
    at most as much as the default prior.
    """
    steep = theta.copy()
    steep[1] = trend

    assert log_prior(steep, WIDE_PRIOR_SD) >= log_prior(steep, PRIOR_SD)


# ==========================================================
# YEARLY SERIES
# ==========================================================

def test_yearly_series_removes_seasonal_cycle(make_monthly_t2m):
    """
    Without trend or noise, the deseasonalised annual mean is the same
    every year: the seasonal cycle must not leak into it.
    """
    t2m = make_monthly_t2m(n_years=10, trend_per_decade=0.0, noise_sd=0.0)

    annual_mean = yearly_series(t2m)["annual_mean"]

    assert annual_mean.max() - annual_mean.min() < 0.05


# ==========================================================
# SAMPLER (slow)
# ==========================================================

TRUE_TREND = 0.30    # °C per decade used to simulate the data
YEARS = np.arange(1950, 2026)


@pytest.fixture(scope="module")
def simulated_fit(tmp_path_factory, make_ar1_series):
    """
    Fit the model once to a simulated series with a known trend, and share
    the result between the tests below (scope="module").
    """
    y = make_ar1_series(YEARS, TRUE_TREND, phi=0.3, sigma=0.4, seed=1)
    out = str(tmp_path_factory.mktemp("bayes")) + "/"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Model_A, "N_STEPS", 4000)
        mp.setattr(Model_A, "BURN_IN", 1000)
        result = run_Bayesian(YEARS, y, out, "sim_")
    return y, out, result


@pytest.mark.slow
def test_recovers_known_trend(simulated_fit):
    """
    The true trend must lie inside the 95% interval, and the median must be close.
    """
    _, _, result = simulated_fit
    m = result["metrics"]

    assert m["trend_lower_95"] < TRUE_TREND < m["trend_upper_95"]
    assert m["trend_C_per_decade"] == pytest.approx(TRUE_TREND, abs=0.1)


@pytest.mark.slow
def test_agrees_with_glsar(simulated_fit):
    """
    The Bayesian trend must match a standard regression with AR(1) errors
    (statsmodels GLSAR) on the same data.
    """
    y, _, result = simulated_fit
    X = sm.add_constant(YEARS - YEARS.mean())
    glsar_trend = GLSAR(y, X, rho=1).iterative_fit(maxiter=20).params[1] * 10

    assert result["metrics"]["trend_C_per_decade"] == pytest.approx(glsar_trend, abs=0.02)


@pytest.mark.slow
def test_sampler_converges(simulated_fit):
    """
    R-hat close to 1 and enough effective samples.
    """
    _, _, result = simulated_fit

    assert result["metrics"]["rhat_max"] < 1.05
    assert result["metrics"]["ess_min"] > 400


@pytest.mark.slow
def test_saves_files_the_app_reads(simulated_fit):
    """
    The posterior, R-hat and ESS files must keep the columns the Streamlit app reads.
    """
    _, out, result = simulated_fit

    posterior = pd.read_csv(out + "sim_posterior_values.csv")
    rhat = pd.read_csv(out + "sim_rhat.csv")
    ess = pd.read_csv(out + "sim_ess.csv")

    assert list(posterior["Parameter"]) == ["beta0", "beta1", "psi", "sigma"]
    assert {"Median", "Lower_68CI", "Upper_68CI", "Minus_Error", "Plus_Error"} <= set(posterior.columns)
    assert list(rhat.columns) == ["Parameter", "Rhat"]
    assert list(ess.columns) == ["Parameter", "ESS"]
    for path in result["artifacts"]:
        assert os.path.exists(path)


@pytest.mark.slow
def test_same_seed_gives_same_chain(short_mcmc):
    """
    Two runs on the same data must give exactly the same samples.
    """
    t = np.linspace(-1.7, 1.7, 30)
    y = 10 + 0.2 * t + np.random.default_rng(0).normal(0, 0.3, 30)

    first = sample_posterior(t, y).get_chain()
    second = sample_posterior(t, y).get_chain()

    np.testing.assert_array_equal(first, second)
