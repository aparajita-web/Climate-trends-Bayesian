"""About page: who built Decadal, how it is built and what is not finished.

Shows the author's profile, the same workflow applied to three research
problems, the code layout, the main design decisions, what the results
taught and the open items. The numbers quoted come from the city results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app.app_components import charts
from app.app_components.data import (CITIES, annual_series, load_data_info, load_history, load_posterior,
                                     load_trend)
from app.app_components.layout import REPOSITORY, footer

PHOTO = Path(__file__).resolve().parent / "photo_profile.jpg"

TOOLS = [
    "Bayesian inference, MCMC",
    "Uncertainty quantification",
    "Time series",
    "Wavelet and Fourier analysis",
    "Python",
    "Unit tests",
    "NumPy, SciPy, pandas, xarray",
    "emcee, ArviZ",
    "statsmodels, scikit-learn",
    "pytest, Git, MLflow",
    "Fortran, SLURM, HPC",
]

LINKS = [
    ("LinkedIn", "https://www.linkedin.com/in/sen-aparajita/", ":material/work:"),
    ("Publications (ORCID)", "https://orcid.org/0000-0003-0752-9794", ":material/article:"),
    ("Email", "mailto:aparajita.prof@gmail.com", ":material/mail:"),
    ("GitHub", REPOSITORY, ":material/code:"),
]

CODE_TREE = """Climate-trends-Bayesian/
├── config/
├── main.py
├── src/climate_trends/
│   ├── pipeline.py
│   ├── download.py
│   ├── openmeteo.py
│   ├── load.py
│   ├── EDA_plot.py
│   ├── Model_A.py
│   └── Model_C_ML.py
├── output/<City>/
├── tests/
├── app/
├── notebooks/
├── pyproject.toml
└── Makefile"""


def project_numbers():
    """Numbers quoted on this page, read from the results of every city."""
    history = load_history(CITIES[0])
    info = load_data_info(CITIES[0])
    phis = [np.tanh(load_posterior(city)["posterior"].loc["psi", "Median"]) for city in CITIES]
    return {
        "years": len(annual_series(history)),
        "months": len(history),
        "n_train": info["Training Observations"],
        "n_test": info["Testing Observations"],
        "test_start": f"{pd.Timestamp(info['Testing Start']):%B %Y}",
        "phi_low": min(phis),
        "phi_high": max(phis),
        "rhat_max": max(load_posterior(city)["rhat_max"] for city in CITIES),
    }


def about_page():
    numbers = project_numbers()

    # Who
    left, right = st.columns([4, 8], gap="large")
    with left:
        st.image(str(PHOTO), width="stretch")
    with right:
        st.title("I fit physical models to noisy data and say how sure I am.")
        st.markdown("**Looking for scientific software development and applied research roles across Europe.**")
        st.write(
            "I'm a computational physicist with 7 years of experience in developing numerical models, "
            "building data analysis pipelines, and communicating scientific results. I completed my PhD in "
            "Cosmology at IISER-TVM, India, followed by two years of postdoctoral research at CNRS in the same "
            "field. Decadal is a toolkit "
            f"pointed at {numbers['years']} years of city temperature and I built it to showcase the skills I've "
            "developed throughout my research journey."
        )
        with st.container(horizontal=True):
            for label, url, icon in LINKS:
                st.link_button(label, url, icon=icon)
        st.markdown("**Tools and methods**")
        st.markdown(" ".join(f":blue-badge[{tool}]" for tool in TOOLS))

    st.divider()

    # One workflow, three problems
    problems = {
        "CMB-Bhārat satellite instrument, PhD": [
            ("Model", "10 multi-spectra simulation ensembles, 3 million pixels each, under 3 models of the "
                      "dominant interfering source."),
            ("Data", "A proposed 20-band instrument, 28 to 850 GHz, for ISRO's ECHO (CMB-Bhārat) mission."),
            ("Fit", "Needlet internal linear combination and Bayesian parameter estimation; about 10 competing "
                    "source models tested for the bias each introduces."),
            ("Uncertainty", "Parameter-recovery bias quantified under noise and signal mixing with Monte Carlo "
                            "ensembles; fed the systematic-error budget of two published papers."),
            ("Deliver", "3 peer-reviewed papers (PRD, MNRAS; 1 first-author, about 60 citations). Showed bands "
                        "above 600 GHz add negligible benefit, informing the band design."),
        ],
        "Planck and WMAP maps, PostDoc": [
            ("Model", "A non-linear model with a 7-dimensional posterior for multi-source satellite data."),
            ("Data", "Observational data from six legacy instruments including Planck and WMAP."),
            ("Fit", "5 multisource components through iterative regression."),
            ("Uncertainty", "Automated fit-quality and consistency checks across 18 channels, with five "
                            "diagnostic plots per run."),
            ("Deliver", "A Git-versioned Python package and scientific report of the analysis."),
        ],
        "ERA5 cities, Decadal": [
            ("Model", "A linear trend with AR(1) residuals, four parameters and explicit priors."),
            ("Data", f"{numbers['months']} months of ERA5 2 m temperature for each of {len(CITIES)} cities, "
                     "with no gaps."),
            ("Fit", "emcee MCMC with R-hat and effective sample-size checks."),
            ("Uncertainty", f"68% credible intervals on every trend and {numbers['n_test']} held-out months "
                            "for three forecasters."),
            ("Deliver", "One result folder per city, MLflow tracking, and this Streamlit application."),
        ],
    }
    st.header("One workflow, different problems")
    st.caption(
        "The work has had the same shape for seven years: write the model down, get the data, fit, quantify "
        "the uncertainty, and deliver something others can use. What changes are the questions I am trying "
        "to answer."
    )
    problem = st.segmented_control("Problems", list(problems), default="ERA5 cities, Decadal",
                                   required=True, key="about_problem")
    for col, (stage, text) in zip(st.columns(len(problems[problem])), problems[problem]):
        with col, st.container(border=True, height="stretch"):
            st.markdown(f"**{stage}**")
            st.caption(text)

    st.divider()

    # How Decadal is built
    st.header("How Decadal is built")
    st.caption(
        "One YAML file per city goes in. A folder of results, an MLflow run and the pages you just used "
        f"come out. The same chain ran for all {len(CITIES)} cities."
    )
    left, right = st.columns([7, 5], gap="large")
    with left:
        steps = [
            ("config/config_<City>.yaml", "one file per city", "City, variable, years, ERA5 grid box and output path."),
            ("pipeline.py", "argparse, MLflow",
             "Runs the whole chain for one city and logs parameters, metrics and files."),
            ("download.py, openmeteo.py", "cdsapi, requests",
             "Monthly 2 m temperature from the Copernicus Climate Data Store, or from Open-Meteo for any "
             "coordinates."),
            ("load.py", "xarray, pandas", "NetCDF in, one clean monthly series out."),
        ]
        for name, library, description in steps:
            with st.container(border=True):
                st.markdown(f"**`{name}`** · {library}")
                st.write(description)
        st.markdown("**Three analyses, same series**")
        analyses = [
            ("EDA_plot.py", "Annual means, anomalies against 1950–1980 and STL decomposition."),
            ("Model_A.py", "Bayesian AR(1) trend sampled with emcee. Posterior, R-hat and ESS to CSV."),
            ("Model_C_ML.py", "Climatology, gradient boosting and SARIMA on a fixed time split."),
        ]
        for col, (name, text) in zip(st.columns(len(analyses)), analyses):
            col.markdown(f"**{name}**")
            col.caption(text)
        with st.container(border=True):
            st.markdown("**`output/<City>/`** · results")
            st.caption("Everything the pages show, plus the MLflow run that records which code and "
                       "configuration produced it.")
    with right:
        st.code(CODE_TREE, language="text")

    st.divider()

    # Five decisions
    decisions = [
        ("AR(1) residuals, not independent years",
         "Instead of ordinary least squares on the annual means.",
         "Warm years follow warm years. Treating them as independent gives a trend interval narrower than the "
         "data justify.",
         f"φ = {numbers['phi_low']:.2f} to {numbers['phi_high']:.2f}",
         f"year-to-year autocorrelation, all {len(CITIES)} cities"),
        ("emcee with the likelihood written out",
         "Instead of a probabilistic programming language with NUTS.",
         "The whole model is a few dozen lines I can defend line by line. Convergence is checked with ArviZ on "
         "every run.",
         f"R-hat ≤ {numbers['rhat_max']:.3f}",
         f"annual-mean model, all {len(CITIES)} cities"),
        ("Annual means for the trend, monthly data for the forecast",
         "Instead of one harmonic model on the monthly series.",
         "The trend question uses a deseasonalised annual series. The forecast keeps the seasonal cycle.",
         f"{numbers['years']} years, {numbers['months']} months",
         "two data paths per city"),
        ("A climatology baseline every model has to beat",
         "Instead of comparing the two learned models with each other.",
         "The median August is a forecast too. The baseline tells us whether a learned model is actually "
         "useful.",
         "MAE benchmark",
         "forecast baseline"),
        ("A fixed time split, no shuffling",
         "Instead of k-fold cross-validation.",
         "Nothing from the future leaks into training, so the score means what a forecaster's score should "
         "mean.",
         f"{numbers['n_train']} train, {numbers['n_test']} test",
         f"cut at {numbers['test_start']}"),
    ]
    st.header("Five decisions, and what they cost")
    st.caption("Each one closed off an alternative. The alternative is named, and so is the evidence that the "
               "choice was worth it.")
    for i, (title, alternative, explanation, value, note) in enumerate(decisions):
        with st.container(border=True, key=f"card_decision_{i}"):
            left, right = st.columns([5, 7], gap="large")
            with left:
                st.subheader(title)
                st.caption(alternative)
            with right:
                st.write(explanation)
                st.markdown(f":blue-badge[{value}] {note}")

    st.divider()

    # Lessons, next to the warming rate of each city
    lessons = [
        ("Autocorrelation is not a detail",
         f"All {len(CITIES)} cities show positive year-to-year autocorrelation. The AR(1) term is the "
         "difference between an honest trend interval and an optimistic one."),
        ("The baseline is the model to beat, not a formality",
         "SARIMA beat the median August in every city. Gradient boosting did not in Berlin. A model that loses "
         "to a lookup table is a result worth reporting, not hiding."),
        ("Convergence is a number, not a feeling",
         "The annual-mean model converged in all four cities. The annual-maximum model did not. Its posterior "
         "diagnostics belong in the analysis rather than being hidden from the reader."),
        ("One method, four different answers",
         "The same Bayesian machinery produces different warming rates in different climates. The method did "
         "not change between cities. The climate did."),
    ]
    st.header("What the numbers taught me")
    left, right = st.columns([7, 5], gap="large")
    with left:
        for title, text in lessons:
            st.subheader(title)
            st.write(text)
    with right, st.container(border=True, key="card_cities"):
        st.subheader(f"Warming per decade, {len(CITIES)} cities")
        st.caption("Posterior median with the 68% credible interval. Bayesian AR(1) trend on annual means.")
        trends = {city: load_trend(city) for city in CITIES}
        st.plotly_chart(charts.city_trends_chart(trends), width="stretch", config={"displayModeBar": False})

    st.divider()

    # Not finished
    open_items = [
        ("The annual-maximum model",
         "Its σ posterior collapsed and the chains did not mix. The likelihood for the extreme series needs a "
         "fix or the toggle comes out."),
        ("Interval coverage",
         "Climatology and SARIMA report 95% intervals. The gradient-boosting interval's coverage is not "
         "documented yet."),
        ("More cities",
         "A fifth configuration already exists. Each new city needs its YAML file, Copernicus credentials and "
         "one pipeline run."),
    ]
    st.header("Not finished")
    st.caption("What a reviewer would find, said first.")
    columns = st.columns(2, gap="large")
    for i, (title, text) in enumerate(open_items):
        with columns[i % 2], st.container(border=True):
            st.subheader(title)
            st.write(text)

    footer()
