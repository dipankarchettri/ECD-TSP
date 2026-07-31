"""Weather data — Open-Meteo ARCHIVE endpoint, not forecast.

  Hourly temperature for specific historical dates, cached to parquet for reproducibility.
  Forecast data changes, so never use it for experiments.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "weather"
_UA = "EVRP-Dissertation/1.0 (academic research)"


def fetch_temperature(
    lat: float,
    lon: float,
    start_date: str | date,
    end_date: str | date,
    cache: bool = True,
) -> pd.Series:
    """Fetch hourly temperature for a date range from Open-Meteo archive.

    Parameters
    ----------
    lat, lon : float
    start_date, end_date : str | date
        ISO format YYYY-MM-DD or date objects.
    cache : bool
        Cache to parquet under data/raw/weather/.

    Returns
    -------
    pd.Series
        Hourly temperature in °C, indexed by datetime.
    """
    if isinstance(start_date, date):
        start_date = start_date.isoformat()
    if isinstance(end_date, date):
        end_date = end_date.isoformat()

    cache_path = _CACHE_DIR / f"temp_{lat:.4f}_{lon:.4f}_{start_date}_{end_date}.parquet"
    if cache and cache_path.exists():
        logger.info("Using cached temperature: %s", cache_path)
        df = pd.read_parquet(cache_path)
        series = df["temperature_2m"]
        series.index = pd.to_datetime(series.index)
        return series

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m",
        "timezone": "auto",
    }
    resp = requests.get(
        _ARCHIVE_URL,
        params=params,
        headers={"User-Agent": _UA},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    times = pd.to_datetime(data["hourly"]["time"])
    temps = data["hourly"]["temperature_2m"]
    series = pd.Series(temps, index=times, name="temperature_2m")

    if cache:
        df = pd.DataFrame({"temperature_2m": series.values}, index=series.index)
        df.to_parquet(cache_path)
        logger.info("Cached temperature to %s", cache_path)

    return series


def temperature_at_hour(series: pd.Series, simulation_hour: int) -> float | None:
    """Look up temperature at a simulation hour index.

    Parameters
    ----------
    series : pd.Series from fetch_temperature
    simulation_hour : int
        Hour index within the horizon (0 = start).

    Returns
    -------
    float | None
        Temperature in °C, or None if index out of range.
    """
    if series is None or simulation_hour < 0 or simulation_hour >= len(series):
        return None
    return float(series.iloc[simulation_hour])
