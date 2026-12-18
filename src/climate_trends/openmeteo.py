"""Download ERA5 monthly 2 m temperature for any place, with no account or API key.

Uses the free Open-Meteo historical API (https://open-meteo.com), which serves the
same ERA5 reanalysis as the Copernicus Climate Data Store. Daily means are averaged
into monthly means, and only complete months are kept. The nearest ERA5 grid cell
is used without height correction, so the values match the CDS monthly means.

The data are saved as a NetCDF file with the same layout as the CDS files
(t2m in kelvin, on valid_time x latitude x longitude), so the rest of the
pipeline reads them the same way. Running again adds only the new months.

Open-Meteo's free API is for non-commercial use. Data: CC BY 4.0,
"Weather data by Open-Meteo.com", from Copernicus C3S ERA5.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FIRST_MONTH = "1950-01-01"
RETRY_WAIT_SECONDS = 65    # the free API allows 600 weighted calls per minute
MAX_TRIES = 4
ATTRIBUTION = "Weather data by Open-Meteo.com (ERA5, Copernicus C3S), CC BY 4.0"


def request_json(params):
    """Ask the Open-Meteo archive API; wait and retry when the minute limit is reached."""
    url = ARCHIVE_URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(1, MAX_TRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == MAX_TRIES:
                raise RuntimeError(f"Open-Meteo request failed (HTTP {error.code}): {error.read()[:200]!r}") from error
            print(f"Open-Meteo rate limit reached, waiting {RETRY_WAIT_SECONDS} s (try {attempt} of {MAX_TRIES})")
            time.sleep(RETRY_WAIT_SECONDS)


def monthly_era5(latitude, longitude, start, end):
    """Monthly mean 2 m temperature (°C) at the ERA5 grid cell nearest to a point.

    Returns the monthly series (complete months only) and the grid cell
    used, as (series, (cell_latitude, cell_longitude))."""
    data = request_json({
        "latitude": latitude,
        "longitude": longitude,
        "start_date": f"{pd.Timestamp(start):%Y-%m-%d}",
        "end_date": f"{pd.Timestamp(end):%Y-%m-%d}",
        "daily": "temperature_2m_mean",
        "models": "era5",
        "timezone": "GMT",
        "cell_selection": "nearest",    # nearest ERA5 cell, as with the CDS files
        "elevation": "nan",             # no height correction
    })
    daily = pd.Series(data["daily"]["temperature_2m_mean"], index=pd.to_datetime(data["daily"]["time"]), dtype=float)

    days_with_data = daily.resample("MS").count()
    complete = days_with_data == days_with_data.index.days_in_month
    monthly = daily.resample("MS").mean()[complete]
    return monthly, (data["latitude"], data["longitude"])


def last_complete_month(today=None):
    """First day of the month before today's month."""
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today()
    return (today.to_period("M") - 1).to_timestamp()


def to_netcdf_layout(monthly, cell):
    """Monthly °C series -> Dataset with t2m in kelvin on one grid cell, like the CDS files."""
    values = monthly.to_numpy()[:, None, None] + 273.15
    return xr.Dataset(
        {"t2m": (("valid_time", "latitude", "longitude"), values, {"units": "K"})},
        coords={"valid_time": monthly.index, "latitude": [cell[0]], "longitude": [cell[1]]},
        attrs={"source": ATTRIBUTION},
    )


def update_openmeteo(latitude, longitude, output_path, today=None):
    """Create or extend the NetCDF file for one place with every complete month up to last month.

    Returns the number of months added."""
    output_path = Path(output_path)
    end_month = last_complete_month(today)
    end_day = end_month + pd.offsets.MonthEnd(0)

    if output_path.exists():
        with xr.open_dataset(output_path) as ds:
            old = ds.load()
        start = pd.Timestamp(old["valid_time"].values.max()) + pd.offsets.MonthBegin(1)
    else:
        old = None
        start = pd.Timestamp(FIRST_MONTH)

    if start > end_month:
        print(f"[UP TO DATE] {output_path} already has every month up to {end_month:%Y-%m}")
        return 0

    print(f"[DOWNLOAD] Open-Meteo ERA5 {start:%Y-%m} to {end_month:%Y-%m} for ({latitude}, {longitude})")
    monthly, cell = monthly_era5(latitude, longitude, start, end_day)
    if monthly.empty:
        print("[UP TO DATE] Open-Meteo has no new complete month yet")
        return 0

    new = to_netcdf_layout(monthly, cell)
    if old is not None:
        new = xr.concat([old, new.assign_coords(latitude=old.latitude, longitude=old.longitude)], dim="valid_time")
        _, first = np.unique(new["valid_time"].values, return_index=True)
        new = new.isel(valid_time=np.sort(first)).sortby("valid_time")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.stem + "_new.nc")
    new.to_netcdf(temp_path)
    temp_path.replace(output_path)
    print(f"[SUCCESS] Added {len(monthly)} month(s) to {output_path}. {ATTRIBUTION}")
    return len(monthly)
