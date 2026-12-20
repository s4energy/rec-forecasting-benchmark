"""Clear-sky global horizontal irradiance (Ineichen model, pvlib) at a site, the shape the forecast tier, the weather
repair, the forecast-weather comparison and the sky-class strata use for hourly radiation."""

import pandas as pd

CLEAR_SKY_MODEL = "ineichen"
MINIMUM_CLEAR_SKY_IRRADIANCE = 1.0


def get_clear_sky_irradiance(times: pd.DatetimeIndex, lat_lon: str) -> pd.Series:
    """Clear sky global horizontal irradiance in W/m² (pvlib `ghi`) at `times` (naive times are read as UTC), location `lat_lon` = "<lat>,<lon>"."""
    from pvlib.location import Location

    latitude, longitude = (float(part) for part in lat_lon.split(","))
    location = Location(latitude, longitude, tz="UTC")
    return location.get_clearsky(times, model=CLEAR_SKY_MODEL)["ghi"]
