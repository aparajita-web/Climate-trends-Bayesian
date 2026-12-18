"""Start the Decadal dashboard: streamlit run run_app.py

Sets up the page, the logo, the top navigation and a thin band of warming
stripes for the chosen city, then runs the chosen page: Predict, Analysis
or About the build.
"""

from pathlib import Path

import streamlit as st

from app.app_components.charts import stripes_band
from app.app_components.data import CITIES, annual_series, load_history
from app.app_components.styles import load_css
from app.app_pages.about import about_page
from app.app_pages.analysis import analysis_page
from app.app_pages.prediction import prediction_page

APP_DIR = Path(__file__).resolve().parent / "app"

st.set_page_config(page_title="Decadal", page_icon=str(APP_DIR / "favicon.svg"), layout="wide")
st.logo(str(APP_DIR / "logo.svg"), size="large")
load_css()

page = st.navigation(
    [
        st.Page(prediction_page, title="Predict", default=True),
        st.Page(analysis_page, title="Analysis", url_path="analysis"),
        st.Page(about_page, title="About the build", url_path="about"),
    ],
    position="top",
)

# Stripes of the chosen city, or of the first city before one is chosen
city = st.session_state.get("city") or st.query_params.get("city")
st.html(stripes_band(annual_series(load_history(city if city in CITIES else CITIES[0]))))

page.run()
