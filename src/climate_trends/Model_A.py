"""Estimate how fast a city is warming with a Bayesian trend model.

Takes the monthly 2 m temperature series of one city (°C) and builds two
yearly series from complete years only: the annual mean (seasonal cycle
removed) and the warmest month of each year. For each series it fits a
straight line with year-to-year correlation (AR(1) residuals), sampled with
emcee.

For each series it saves, as CSV files: the posterior summary (68% and 95%
intervals), R-hat, ESS and a prior-sensitivity check; and, as PNG plots:
the chains, the corner plot and a posterior predictive check. It returns a
result dictionary (params, metrics, artifacts) for MLflow.

The file also keeps a monthly model with seasonal harmonics, used in
notebooks/02_Model_A.ipynb.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import emcee
import corner
import arviz as az
from statsmodels.tsa.seasonal import STL


# Sampler settings
N_WALKERS = 32
N_STEPS = 10000
BURN_IN = 2000
THIN = 10
SEED = 0

# Prior widths (standard deviations) on the standardised time axis;
# psi = 0.5 keeps phi = tanh(psi) mostly between -0.76 and 0.76
PRIOR_SD = {"beta0": 10.0, "beta1": 2.0, "psi": 0.5, "sigma": 2.0}

# Wider trend prior for the prior-sensitivity check
WIDE_PRIOR_SD = {**PRIOR_SD, "beta1": 10.0}

PARAMETERS = ["beta0", "beta1", "psi", "sigma"]


# The model

def climate_model(theta, t):
    """Straight line: beta0 + beta1 * t."""
    beta0, beta1, psi, sigma = theta
    return beta0 + beta1 * t


def log_prior(theta, prior_sd=PRIOR_SD):
    """Gaussian priors centred on zero; sigma must be positive."""
    if theta[3] <= 0:
        return -np.inf
    return -0.5 * sum((value / prior_sd[name]) ** 2 for name, value in zip(PARAMETERS, theta))


def log_likelihood(theta, t, y):
    """AR(1) likelihood: each year's residual depends on the year before,
    with phi = tanh(psi) so that phi stays between -1 and 1."""
    beta0, beta1, psi, sigma = theta
    phi = np.tanh(psi)

    r = y - climate_model(theta, t)
    ar_resid = r[1:] - phi * r[:-1]

    return -0.5 * np.sum((ar_resid / sigma) ** 2 + np.log(2 * np.pi * sigma ** 2))


def log_probability(theta, t, y, prior_sd=PRIOR_SD):
    """Log prior plus log likelihood."""
    lp = log_prior(theta, prior_sd)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, t, y)


# Monthly model with seasonal harmonics (used in notebooks/02_Model_A.ipynb)

def climate_model_harmonics(theta, t_trend, t_harmonic, nharm):

    beta0 = theta[0]
    beta1 = theta[1]

    # Harmonic coefficients
    a = theta[2:2+nharm]
    b = theta[2+nharm:2+2*nharm]

    model = beta0 + beta1 * t_trend

    # Harmonic seasonal terms
    for k in range(1, nharm + 1):

        model += (
            a[k-1] * np.cos(2*np.pi*k*t_harmonic)
            + b[k-1] * np.sin(2*np.pi*k*t_harmonic)
        )

    return model


def log_prior_harmonics(theta, nharm):

    beta0 = theta[0]
    beta1 = theta[1]

    a = theta[2:2+nharm]
    b = theta[2+nharm:2+2*nharm]

    psi   = theta[-2]
    sigma = theta[-1]

    # sigma must be positive
    if sigma <= 0:
        return -np.inf

    lp = 0.0

    # Intercept prior
    lp += -0.5 * (beta0 / 10.0)**2

    # Trend prior
    lp += -0.5 * (beta1 / 0.3)**2

    # Harmonic priors
    for ak in a:
        lp += -0.5 * (ak / 5.0)**2

    for bk in b:
        lp += -0.5 * (bk / 5.0)**2

    # AR1 tanh(psi) prior
    lp += -0.5 * (psi / 0.3)**2

    # Noise prior
    lp += -0.5 * (sigma / 2.0)**2

    return lp


def log_likelihood_harmonics(theta, t_trend, t_harmonic, y, nharm):

    psi   = theta[-2]
    sigma = theta[-1]

    phi = np.tanh(psi)

    # Deterministic model
    model = climate_model_harmonics(
        theta,
        t_trend,
        t_harmonic,
        nharm
    )

    # Residuals
    r = y - model

    # AR1 residuals
    ar_resid = r[1:] - phi * r[:-1]

    loglike = -0.5 * np.sum(
        (ar_resid / sigma)**2
        + np.log(2*np.pi*sigma**2)
    )

    return loglike


def log_probability_harmonics(theta,
                    t_trend,
                    t_harmonic,
                    y,
                    nharm):

    lp = log_prior_harmonics(theta, nharm)

    if not np.isfinite(lp):
        return -np.inf

    return lp + log_likelihood_harmonics(
        theta,
        t_trend,
        t_harmonic,
        y,
        nharm
    )


# Prepare the yearly series

def yearly_series(t2m):
    """Annual mean (seasonal cycle removed) and warmest month of each year,
    for complete years only (12 months)."""
    series = t2m.to_series().dropna().sort_index()
    seasonal = STL(series, period=12, robust=True).fit().seasonal

    yearly = pd.DataFrame({
        "annual_mean": (series - seasonal).groupby(series.index.year).mean(),
        "warmest_month": series.groupby(series.index.year).max(),
        "n_months": series.groupby(series.index.year).size(),
    })

    incomplete = yearly.index[yearly["n_months"] < 12].tolist()
    if incomplete:
        print(f"Leaving out incomplete year(s) {incomplete} from the trend")
    return yearly[yearly["n_months"] == 12].drop(columns="n_months")


# Sample the posterior

def sample_posterior(t, y, prior_sd=PRIOR_SD):
    """Run emcee from a fixed seed and return the sampler."""
    rng = np.random.default_rng(SEED)
    initial = np.array([y.mean(), 0.01, 0.5, 2.0])
    pos = initial + 1e-4 * rng.standard_normal((N_WALKERS, len(PARAMETERS)))

    sampler = emcee.EnsembleSampler(N_WALKERS, len(PARAMETERS), log_probability, args=(t, y, prior_sd))
    sampler.random_state = np.random.RandomState(SEED).get_state()
    sampler.run_mcmc(pos, N_STEPS, progress=True)
    return sampler


def run_Bayesian(years, y, output_dir, run_name):
    """Fit the trend model to one yearly series and save the results.

    years: calendar years; y: one value per year (°C).
    The trend is reported in °C per decade.
    """
    years = np.asarray(years, dtype=float)
    y = np.asarray(y, dtype=float)
    t = (years - years.mean()) / years.std()
    to_decade = 10 / years.std()    # slope per standardised unit -> °C per decade

    sampler = sample_posterior(t, y)
    samples = sampler.get_chain(discard=BURN_IN, thin=THIN, flat=True)

    # Posterior summary with 68% and 95% intervals
    rows = []
    for i, name in enumerate(PARAMETERS):
        q025, q16, q50, q84, q975 = np.percentile(samples[:, i], [2.5, 16, 50, 84, 97.5])
        rows.append({"Parameter": name, "Median": q50, "Lower_68CI": q16, "Upper_68CI": q84,
                     "Minus_Error": q50 - q16, "Plus_Error": q84 - q50,
                     "Lower_95CI": q025, "Upper_95CI": q975})
    posterior_df = pd.DataFrame(rows)
    posterior_df.to_csv(output_dir + run_name + "posterior_values.csv", index=False)

    # Diagnostics after burn-in: R-hat across walkers, ESS from the autocorrelation time
    chain = sampler.get_chain(discard=BURN_IN)    # steps x walkers x parameters
    tau = sampler.get_autocorr_time(discard=BURN_IN, tol=0)
    rhat = [float(az.rhat(chain[:, :, i].T)) for i in range(len(PARAMETERS))]
    ess = N_WALKERS * (N_STEPS - BURN_IN) / tau
    pd.DataFrame({"Parameter": PARAMETERS, "Rhat": rhat}).to_csv(output_dir + run_name + "rhat.csv", index=False)
    pd.DataFrame({"Parameter": PARAMETERS, "ESS": ess}).to_csv(output_dir + run_name + "ess.csv", index=False)

    # Prior sensitivity: the same fit with a much wider trend prior
    wide = sample_posterior(t, y, WIDE_PRIOR_SD)
    wide_trend = np.median(wide.get_chain(discard=BURN_IN, thin=THIN, flat=True)[:, 1]) * to_decade
    trend = posterior_df.set_index("Parameter").loc["beta1"] * to_decade
    pd.DataFrame({
        "Prior": [f"beta1 ~ N(0, {PRIOR_SD['beta1']:g})", f"beta1 ~ N(0, {WIDE_PRIOR_SD['beta1']:g})"],
        "Trend_C_per_decade": [trend["Median"], wide_trend],
    }).to_csv(output_dir + run_name + "prior_sensitivity.csv", index=False)

    # Plot the chains
    full_chain = sampler.get_chain()
    fig, axes = plt.subplots(len(PARAMETERS), figsize=(10, 12), sharex=True)
    for i, name in enumerate(PARAMETERS):
        axes[i].plot(full_chain[:, :, i], alpha=0.5)
        axes[i].axvline(BURN_IN, color="black", linestyle="dashed")
        axes[i].set_ylabel(name)
    axes[-1].set_xlabel("Step")
    fig.tight_layout()
    fig.savefig(output_dir + run_name + "sample_chain_plot.png")
    plt.close(fig)

    # Corner plot, with psi converted to phi
    corner_samples = samples.copy()
    corner_samples[:, 2] = np.tanh(corner_samples[:, 2])
    fig = corner.corner(corner_samples, labels=[r"$\beta_0$", r"$\beta_1$", r"$\phi$", r"$\sigma$"],
                        show_titles=True, title_fmt=".3f", quantiles=[0.16, 0.5, 0.84])
    fig.savefig(output_dir + run_name + "corner_plot.png")
    plt.close(fig)

    # Posterior predictive check: simulate series from the posterior and compare with the data
    rng = np.random.default_rng(SEED)
    draws = samples[rng.choice(len(samples), size=500, replace=False)]
    simulated = np.empty((len(draws), len(y)))
    for k, (beta0, beta1, psi, sigma) in enumerate(draws):
        phi = np.tanh(psi)
        r = np.empty(len(y))
        r[0] = rng.normal(0, sigma / np.sqrt(1 - phi ** 2))
        for j in range(1, len(y)):
            r[j] = phi * r[j - 1] + rng.normal(0, sigma)
        simulated[k] = beta0 + beta1 * t + r
    sim_lower, sim_upper = np.percentile(simulated, [2.5, 97.5], axis=0)
    ppc_coverage = np.mean((y >= sim_lower) & (y <= sim_upper))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(years, sim_lower, sim_upper, alpha=0.3, label="95% of simulated series")
    ax.plot(years, y, "o-", color="black", label="Observed")
    ax.set_xlabel("Year")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"Posterior predictive check: {ppc_coverage:.0%} of years inside the 95% band")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir + run_name + "ppc_plot.png")
    plt.close(fig)

    print(f"{run_name}: trend {trend['Median']:.3f} °C per decade "
          f"(-{trend['Minus_Error']:.3f} / +{trend['Plus_Error']:.3f}), "
          f"wide prior {wide_trend:.3f}, max R-hat {max(rhat):.3f}, min ESS {ess.min():.0f}")

    params = {"n_walkers": N_WALKERS, "n_steps": N_STEPS, "burn_in": BURN_IN, "thin": THIN, "seed": SEED,
              **{f"prior_sd_{k}": v for k, v in PRIOR_SD.items()},
              "first_year": int(years[0]), "last_year": int(years[-1]), "n_years": len(years)}
    metrics = {
        "trend_C_per_decade": trend["Median"],
        "trend_minus_error": trend["Minus_Error"],
        "trend_plus_error": trend["Plus_Error"],
        "trend_lower_95": trend["Lower_95CI"],
        "trend_upper_95": trend["Upper_95CI"],
        "trend_wide_prior": wide_trend,
        "phi_median": float(np.median(np.tanh(samples[:, 2]))),
        "rhat_max": max(rhat),
        "ess_min": float(ess.min()),
        "acceptance_fraction": float(sampler.acceptance_fraction.mean()),
        "autocorr_time_max": float(tau.max()),
        "ppc_coverage_95": float(ppc_coverage),
    }
    artifacts = [output_dir + run_name + f for f in ["posterior_values.csv", "rhat.csv", "ess.csv",
                                                     "prior_sensitivity.csv", "sample_chain_plot.png",
                                                     "corner_plot.png", "ppc_plot.png"]]
    return {"name": run_name, "params": params, "metrics": metrics, "artifacts": artifacts}
