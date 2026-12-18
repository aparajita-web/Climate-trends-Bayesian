"""Tests for the ERA5 update step (climate_trends.download.update_era5).

The real CDS service is replaced by a fake client, so the tests need no
internet and no credentials. The fake writes a small NetCDF file with the
months that CDS would return for the request.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_trends import download

AREA = [49.0, 2.0, 48.5, 2.5]


def era5_file(path, months):
    """Write a small ERA5-like NetCDF file: t2m in kelvin on a 2 x 2 grid."""
    months = pd.DatetimeIndex(months)
    values = 280 + np.arange(len(months), dtype=float)[:, None, None] * np.ones((1, 2, 2))
    xr.Dataset(
        {"t2m": (("valid_time", "latitude", "longitude"), values)},
        coords={"valid_time": months, "latitude": [49.0, 48.5], "longitude": [2.0, 2.5]},
    ).to_netcdf(path)


class FakeCDSClient:
    """Stands in for cdsapi.Client: records each request and writes the months
    CDS would return (every requested year x month up to the last month published)."""

    requests = []
    last_published = pd.Timestamp("2027-01-01")

    def retrieve(self, name, request, target):
        FakeCDSClient.requests.append(request)
        months = [pd.Timestamp(f"{y}-{m}-01") for y in request["year"] for m in request["month"]]
        era5_file(target, sorted(m for m in months if m <= self.last_published))


@pytest.fixture
def fake_cds(monkeypatch):
    FakeCDSClient.requests = []
    monkeypatch.setattr(download.cdsapi, "Client", FakeCDSClient)
    return FakeCDSClient


def stored_months(path):
    with xr.open_dataset(path) as ds:
        return pd.DatetimeIndex(ds["valid_time"].values)


def test_up_to_date_file_is_not_downloaded(tmp_path, fake_cds):
    """
    If the file already has every published month, CDS must not be called.
    """
    path = tmp_path / "era5.nc"
    era5_file(path, pd.date_range("2026-01-01", "2026-10-01", freq="MS"))

    download.update_era5("2m_temperature", AREA, path, today="2026-12-15")

    assert fake_cds.requests == []


def test_missing_months_are_added(tmp_path, fake_cds):
    """
    A file ending in July 2026, updated in mid-December, must gain August to
    October (the update waits two months for ERA5 to be published).
    """
    path = tmp_path / "era5.nc"
    era5_file(path, pd.date_range("2026-01-01", "2026-07-01", freq="MS"))

    download.update_era5("2m_temperature", AREA, path, today="2026-12-15")

    assert list(stored_months(path)) == list(pd.date_range("2026-01-01", "2026-10-01", freq="MS"))
    assert fake_cds.requests[0]["month"] == ["08", "09", "10"]


def test_update_across_new_year_keeps_old_values_and_no_duplicates(tmp_path, fake_cds):
    """
    Missing December 2026 and January 2027: CDS is asked for both years and
    both months, so it also sends January 2026 again. The stored January 2026
    must be kept, and every month must appear once.
    """
    path = tmp_path / "era5.nc"
    era5_file(path, pd.date_range("2026-01-01", "2026-11-01", freq="MS"))
    with xr.open_dataset(path) as ds:
        old_january = float(ds["t2m"].sel(valid_time="2026-01-01").mean())

    download.update_era5("2m_temperature", AREA, path, today="2027-03-15")

    months = stored_months(path)
    assert not months.has_duplicates
    assert months.is_monotonic_increasing
    assert months[-1] == pd.Timestamp("2027-01-01")
    with xr.open_dataset(path) as ds:
        assert float(ds["t2m"].sel(valid_time="2026-01-01").mean()) == old_january


def test_missing_file_raises(tmp_path, fake_cds):
    """
    update_era5 only extends an existing file; a missing file is an error.
    """
    with pytest.raises(FileNotFoundError):
        download.update_era5("2m_temperature", AREA, tmp_path / "missing.nc", today="2026-12-15")
