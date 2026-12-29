"""Geocoding router: search city coordinates via Open-Meteo Geocoding API."""

import logging
from typing import List
import httpx
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from app.schemas.user import CitySearchResult
from app.services.rate_limit import check_rate_limit, rate_limit

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/geo", tags=["Geocoding"])

OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
# Polityka Nominatim wymaga identyfikowalnego User-Agent (oraz max ~1 zapytanie/s).
NOMINATIM_HEADERS = {"User-Agent": "AirQ-Predictor/1.0 (student project)"}
# Kolejność: od najbardziej do najmniej konkretnej nazwy miejscowości.
PLACE_KEYS = ("city", "town", "village", "municipality", "hamlet", "suburb", "county")


class ReverseGeocodeResult(BaseModel):
    """Nearest place name for a point on the map (may be empty)."""

    name: str | None = None
    display_name: str | None = None


@router.get(
    "/cities",
    response_model=List[CitySearchResult],
    summary="Wyszukiwanie miejscowości (autouzupełnianie)",
    dependencies=[Depends(rate_limit("geo_cities", max_requests=60, window_seconds=60))],
)
async def search_cities(
    q: str = Query(..., min_length=2, max_length=120, description="Nazwa miejscowości do wyszukania"),
    count: int = Query(6, ge=1, le=15, description="Maksymalna liczba wyników"),
):
    """Search for cities matching query using Open-Meteo Geocoding API.

    Returns latitude, longitude, country, and admin region for suggestions.
    """
    clean_query = q.strip()
    if len(clean_query) < 2:
        return []

    params = {
        "name": clean_query,
        "count": count,
        "language": "pl",
        "format": "json",
    }

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(OPEN_METEO_GEOCODING_URL, params=params)
            response.raise_for_status()
            data = response.json()

            results = data.get("results", [])
            output = []
            for item in results:
                output.append(
                    CitySearchResult(
                        id=item.get("id"),
                        name=item.get("name"),
                        latitude=item.get("latitude"),
                        longitude=item.get("longitude"),
                        country=item.get("country"),
                        country_code=item.get("country_code"),
                        admin1=item.get("admin1"),
                    )
                )
            return output
    except Exception as exc:
        logger.warning(f"Error querying Open-Meteo Geocoding API: {exc}")
        return []


@router.get(
    "/reverse",
    response_model=ReverseGeocodeResult,
    summary="Nazwa miejscowości dla współrzędnych (reverse geocoding)",
    dependencies=[Depends(rate_limit("geo_reverse", max_requests=25, window_seconds=60))],
)
async def reverse_geocode(
    lat: float = Query(..., ge=-90, le=90, description="Szerokość geograficzna"),
    lon: float = Query(..., ge=-180, le=180, description="Długość geograficzna"),
):
    """Find the nearest place name for exact coordinates picked on the map.

    Never fails the request: when the external service is unavailable an empty
    result is returned and the frontend falls back to showing the coordinates.
    """
    # Ochrona przed przekroczeniem limitu 1 req/s Nominatim i banem IP serwera.
    check_rate_limit("nominatim_global", "global", max_requests=45, window_seconds=60)
    params = {
        "format": "jsonv2",
        "lat": lat,
        "lon": lon,
        "zoom": 14,
        "addressdetails": 1,
        "accept-language": "pl",
    }

    try:
        async with httpx.AsyncClient(timeout=5.0, headers=NOMINATIM_HEADERS) as client:
            response = await client.get(NOMINATIM_REVERSE_URL, params=params)
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        logger.warning(f"Error querying Nominatim reverse geocoding: {exc}")
        return ReverseGeocodeResult()

    address = data.get("address") or {}
    name = next((address[key] for key in PLACE_KEYS if address.get(key)), None)
    return ReverseGeocodeResult(name=name, display_name=data.get("display_name"))
