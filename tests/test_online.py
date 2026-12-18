"""Checks against the real Open-Meteo service (needs internet).

Not run by default; run with: pytest -m online
The weekly GitHub workflow source-check.yml runs it, so a change on the
Open-Meteo side is noticed before users hit it.
"""

import numpy as np
import pandas as pd
import pytest
import yaml

from climate_trends import load, openmeteo


@pytest.mark.online
def test_open_meteo_matches_the_cds_data_for_paris():
    """
    One year of Open-Meteo ERA5 monthly means must match the CDS file in
    data/raw to within 0.05 °C every month.
    """
    with open("config/config_Paris.yaml") as f:
        config = yaml.safe_load(f)
    north, west, south, east = config["area"]
    cds = load.load_single_file(config["output_path"])["t2m"].sel(
        latitude=(north + south) / 2, longitude=(west + east) / 2, method="nearest")
    cds_monthly = (cds - 273.15).to_series()
    cds_monthly.index = pd.to_datetime(cds_monthly.index).to_period("M").to_timestamp()

    monthly, cell = openmeteo.monthly_era5(float(cds.latitude), float(cds.longitude), "2024-01-01", "2024-12-31")

    assert len(monthly) == 12
    assert cell == pytest.approx((float(cds.latitude), float(cds.longitude)), abs=0.01)
    assert np.abs(monthly - cds_monthly.loc[monthly.index]).max() < 0.05
