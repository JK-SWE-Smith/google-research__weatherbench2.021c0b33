# Copyright 2023 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Routines for enforcing and verifying schemas."""
from collections import abc
from typing import Optional

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray


def apply_time_conventions(
    forecast: xarray.Dataset, by_init: bool
) -> xarray.Dataset:
  """Apply WeatherBench2 time name conventions onto a forecast dataset."""
  forecast = forecast.copy()
  if 'prediction_timedelta' in forecast.coords:
    forecast = forecast.rename({'prediction_timedelta': 'lead_time'})
    if by_init:
      # Need to rename time dimension because different from time dimension in
      # truth dataset
      forecast = forecast.rename({'time': 'init_time'})
      valid_time = forecast.init_time + forecast.lead_time
      forecast.coords['valid_time'] = valid_time
      assert not hasattr(
          forecast, 'time'
      ), f'Forecast should not have time dimension at this point: {forecast}'
    else:
      init_time = forecast.time - forecast.lead_time
      forecast.coords['init_time'] = init_time
  return forecast


ALL_3D_VARIABLES = (
    'geopotential',
    'temperature',
    'u_component_of_wind',
    'v_component_of_wind',
    'specific_humidity',
)

ALL_2D_VARIABLES = ('2m_temperature',)


# Mean of equitorial and polar radius
EARTH_RADIUS_M = 1000 * (6357 + 6378) / 2


def mock_truth_data(*, variables_3d: abc.Sequence[str]=ALL_3D_VARIABLES,
    variables_2d: abc.Sequence[str]=ALL_2D_VARIABLES, levels: abc.Sequence[
    int]=(500, 700, 850), spatial_resolution_in_degrees: float=10.0,
    time_start: str='2020-01-01', time_stop: str='2021-01-01',
    time_resolution: str='1 day', dtype: npt.DTypeLike=np.float32
    ) ->xarray.Dataset:
    """Create a mock truth dataset with all zeros for testing."""
    # Create time coordinate
    time = pd.date_range(
        start=time_start, end=time_stop, freq=time_resolution
    )
    
    # Create latitude and longitude coordinates
    # Using -90 to 90 for latitude and 0 to 360 for longitude (global grid)
    lat = np.arange(
        -90, 90 + spatial_resolution_in_degrees, spatial_resolution_in_degrees
    )
    lon = np.arange(
        0, 360 + spatial_resolution_in_degrees, spatial_resolution_in_degrees
    )
    
    # Create the dataset with coordinates
    ds = xarray.Dataset(
        coords={
            'time': time,
            'lat': lat,
            'lon': lon,
        }
    )
    
    # Add 3D variables (with level dimension)
    for var in variables_3d:
        data = np.zeros(
            (len(time), len(levels), len(lat), len(lon)), dtype=dtype
        )
        ds[var] = (('time', 'level', 'lat', 'lon'), data)
    
    # Add 2D variables (without level dimension)
    for var in variables_2d:
        data = np.zeros((len(time), len(lat), len(lon)), dtype=dtype)
        ds[var] = (('time', 'lat', 'lon'), data)
    
    return ds


def mock_forecast_data(
    *,
    lead_start: str = '0 day',
    lead_stop: str = '10 day',
    lead_resolution: str = '1 day',
    ensemble_size: Optional[int] = None,
    **kwargs,
):
  """Create a mock forecast dataset with all zeros for testing."""
  lead_time = pd.timedelta_range(
      pd.Timedelta(lead_start),
      pd.Timedelta(lead_stop),
      freq=pd.Timedelta(lead_resolution),
  )
  ds = mock_truth_data(**kwargs)
  ds = ds.expand_dims(prediction_timedelta=lead_time)
  if ensemble_size is not None:
    ds = ds.expand_dims(realization=ensemble_size)
  return ds


def mock_hourly_climatology_data(
    *,
    hour_interval: int = 1,
    variables_3d: abc.Sequence[str] = ALL_3D_VARIABLES,
    variables_2d: abc.Sequence[str] = ALL_2D_VARIABLES,
    levels: abc.Sequence[int] = (500, 700, 850),
    spatial_resolution_in_degrees: float = 10.0,
    dtype: npt.DTypeLike = np.float32,
) -> xarray.Dataset:
    """Create a mock hourly climatology dataset with all zeros for testing."""
    num_latitudes = round(180 / spatial_resolution_in_degrees) + 1
    num_longitudes = round(360 / spatial_resolution_in_degrees)
    
    # Create hours based on hour_interval
    # If hour_interval is 1, we have 24 hours (0-23)
    # If hour_interval is 3, we have 8 hours (0, 3, 6, 9, 12, 15, 18, 21)
    num_hours = round(24 / hour_interval)
    hours = np.arange(0, num_hours * hour_interval, hour_interval)
    
    coords = {
        'hour': hours,
        'latitude': np.linspace(-90, 90, num_latitudes),
        'longitude': np.linspace(0, 360, num_longitudes, endpoint=False),
    }
    
    dims_3d = ('hour', 'level', 'longitude', 'latitude')
    shape_3d = tuple(coords[dim].size for dim in dims_3d)
    data_vars_3d = {k: (dims_3d, np.zeros(shape_3d, dtype)) for k in variables_3d}
    if not data_vars_3d:
        coords['level'] = np.array(levels)
    
    dims_2d = ('hour', 'longitude', 'latitude')
    shape_2d = tuple(coords[dim].size for dim in dims_2d)
    data_vars_2d = {k: (dims_2d, np.zeros(shape_2d, dtype)) for k in variables_2d}
    
    data_vars = {**data_vars_3d, **data_vars_2d}
    return xarray.Dataset(data_vars, coords)
