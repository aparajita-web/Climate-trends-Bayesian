"""Tests for the keyless data source (climate_trends.openmeteo).

The Open-Meteo service is replaced by a fake that answers like the real API:
daily values for the requested dates, and null for days not published yet.
No test uses the internet.
"""

import io
import urllib.error

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_trends import load, openmeteo

CELL = (48.75, 2.25)            # grid cell the fake service reports back
LAST_PUBLISHED = "2026-12-06"   # days after this come back as null


def fake_daily_temperature(dates):
    """Known daily values (°C): a seasonal cycle plus the day of the month / 100."""
    return np.asarray(12 + 8 * np.sin(2 * np.pi * (dates.dayofyear - 100) / 365) + dates.day / 100)


class FakeOpenMeteo:
    """Stands in for openmeteo.request_json and records every request."""

    def __init__(self):
        self.requests = []

    def __call__(self, params):
        self.requests.append(params)
        dates = pd.date_range(params["start_date"], params["end_date"], freq="D")
        values = [None if d > pd.Timestamp(LAST_PUBLISHED) else float(v)
                  for d, v in zip(dates, fake_daily_temperature(dates))]
        return {"latitude": CELL[0], "longitude": CELL[1],
                "daily": {"time": [f"{d:%Y-%m-%d}" for d in dates], "temperature_2m_mean": values}}


@pytest.fixture
def fake_api(monkeypatch):
    fake = FakeOpenMeteo()
    monkeypatch.setattr(openmeteo, "request_json", fake)
    return fake


def stored(path):
    with xr.open_dataset(path) as ds:
        return ds.load()


def test_monthly_means_use_complete_months_only(fake_api):
    """
    November is complete and must equal the mean of its days; December has only
    6 published days, so it must be left out.
    """
    monthly, cell = openmeteo.monthly_era5(48.8, 2.3, "2026-11-01", "2026-12-31")

    november = pd.date_range("2026-11-01", "2026-11-30", freq="D")
    assert list(monthly.index) == [pd.Timestamp("2026-11-01")]
    assert monthly.iloc[0] == pytest.approx(fake_daily_temperature(november).mean())
    assert cell == CELL


def test_request_asks_for_nearest_cell_without_height_correction(fake_api):
    """
    These two settings make the values match the CDS monthly means.
    """
    openmeteo.monthly_era5(48.8, 2.3, "2026-11-01", "2026-11-30")

    params = fake_api.requests[0]
    assert params["cell_selection"] == "nearest"
    assert params["elevation"] == "nan"
    assert params["models"] == "era5"


def test_first_run_downloads_from_1950_in_the_cds_layout(fake_api, tmp_path):
    """
    A new place gets every complete month from January 1950 to last month,
    stored as t2m in kelvin on valid_time x latitude x longitude.
    """
    path = tmp_path / "lyon.nc"

    added = openmeteo.update_openmeteo(45.76, 4.84, path, today="2026-12-12")

    ds = stored(path)
    months = pd.DatetimeIndex(ds["valid_time"].values)
    assert months[0] == pd.Timestamp("1950-01-01")
    assert months[-1] == pd.Timestamp("2026-11-01")
    assert added == len(months) == 12 * 76 + 11
    assert ds["t2m"].dims == ("valid_time", "latitude", "longitude")
    assert 250 < float(ds["t2m"].mean()) < 320    # kelvin


def test_second_run_adds_only_new_months(fake_api, tmp_path):
    """
    A month later, only December is requested and added; old values stay.
    """
    path = tmp_path / "lyon.nc"
    openmeteo.update_openmeteo(45.76, 4.84, path, today="2026-11-20")
    before = stored(path)

    added = openmeteo.update_openmeteo(45.76, 4.84, path, today="2026-12-12")

    after = stored(path)
    assert added == 1
    assert fake_api.requests[-1]["start_date"] == "2026-11-01"
    assert pd.Timestamp(after["valid_time"].values[-1]) == pd.Timestamp("2026-11-01")
    assert not pd.DatetimeIndex(after["valid_time"].values).has_duplicates
    xr.testing.assert_equal(after.isel(valid_time=slice(0, -1)), before)


def test_up_to_date_file_makes_no_request(fake_api, tmp_path):
    path = tmp_path / "lyon.nc"
    openmeteo.update_openmeteo(45.76, 4.84, path, today="2026-12-12")
    n_requests = len(fake_api.requests)

    added = openmeteo.update_openmeteo(45.76, 4.84, path, today="2026-12-28")

    assert added == 0
    assert len(fake_api.requests) == n_requests


def test_pipeline_reads_the_file_like_a_cds_file(fake_api, tmp_path):
    """
    The pipeline selects the nearest grid point and converts to °C; the
    result must be the monthly series that was downloaded.
    """
    path = tmp_path / "lyon.nc"
    openmeteo.update_openmeteo(45.76, 4.84, path, today="2026-12-12")
    monthly, _ = openmeteo.monthly_era5(45.76, 4.84, "1950-01-01", "2026-11-30")

    t2m = load.load_single_file(str(path))["t2m"].sel(latitude=45.76, longitude=4.84, method="nearest") - 273.15

    np.testing.assert_allclose(t2m.values, monthly.values, atol=1e-6)


def http_error(code):
    return urllib.error.HTTPError(openmeteo.ARCHIVE_URL, code, "error", {}, io.BytesIO(b'{"reason": "test"}'))


def test_rate_limit_waits_and_retries(monkeypatch):
    """
    After an HTTP 429 (too many requests) the request is tried again.
    """
    answers = [http_error(429), io.BytesIO(b'{"daily": {}}')]

    def fake_urlopen(url, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    waits = []
    monkeypatch.setattr(openmeteo.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(openmeteo.time, "sleep", waits.append)

    assert openmeteo.request_json({"latitude": 1}) == {"daily": {}}
    assert waits == [openmeteo.RETRY_WAIT_SECONDS]


def test_other_errors_stop_with_a_clear_message(monkeypatch):
    def fake_urlopen(url, timeout):
        raise http_error(400)

    monkeypatch.setattr(openmeteo.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(RuntimeError, match="HTTP 400"):
        openmeteo.request_json({"latitude": 1})
