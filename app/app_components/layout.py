"""Page parts shared by the dashboard pages: the city picker and the footer."""

import pandas as pd
import streamlit as st

from app.app_components.data import CITIES, load_data_info

REPOSITORY = "https://github.com/aparajita-web/Climate-trends-Bayesian"


def city_picker():
    """City buttons. The choice is kept across pages and shown in the URL (?city=...)."""
    return st.segmented_control(
        "City", CITIES, default=CITIES[0], required=True, key="city",
        bind="query-params", persist_state="session", width="stretch",
    )


def footer():
    """Author, data source, how recent the data is and a link to the code."""
    info = load_data_info(CITIES[0])
    freshness = f"Data through {pd.Timestamp(info['Data End']):%B %Y}"
    # Files from runs before the update date was saved have no "Last Updated" row
    if "Last Updated" in info:
        freshness += f", last updated {pd.Timestamp(info['Last Updated']):%d %B %Y}"
    st.divider()
    left, right = st.columns([4, 1])
    left.caption("Built by Dr. Aparajita Sen, physicist. Data: ERA5 monthly means, Copernicus C3S. "
                 f"{freshness}.")
    right.markdown(f"[Source on GitHub]({REPOSITORY})")
