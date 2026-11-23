"""Wycinek bazy treningowej (pomiary GIOŚ + pogoda ERA5) dla analityki w aplikacji."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from app.config import settings
from app.services.retraining import base_path

MAX_CITY_KM = 120.0


class TrainingSliceError(ValueError):
    pass


def training_csv_path() -> Path:
    root = Path(settings.MODELS_DIR).parent
    extended = root / "extended_training.csv"
    if extended.is_file() and extended.stat().st_size > 1000:
        return extended
    return base_path()


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p = math.pi / 180
    a = (
        0.5
        - math.cos((lat2 - lat1) * p) / 2
        + math.cos(lat1 * p) * math.cos(lat2 * p) * (1 - math.cos((lon2 - lon1) * p)) / 2
    )
    return 12742 * math.asin(math.sqrt(a))


def _city_catalog(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby("city", as_index=False)
        .agg(latitude=("latitude", "first"), longitude=("longitude", "first"))
        .dropna(subset=["latitude", "longitude"])
    )


def pick_nearest_city(lat: float, lon: float, frame: pd.DataFrame) -> tuple[str, float, float, float]:
    catalog = _city_catalog(frame)
    if catalog.empty:
        raise TrainingSliceError("Plik treningowy nie zawiera miast ze współrzędnymi.")
    best = None
    for row in catalog.itertuples(index=False):
        dist = _distance_km(lat, lon, float(row.latitude), float(row.longitude))
        if best is None or dist < best[0]:
            best = (dist, row.city, float(row.latitude), float(row.longitude))
    assert best is not None
    dist, city, clat, clon = best
    if dist > MAX_CITY_KM:
        raise TrainingSliceError(
            f"Brak historii GIOŚ w promieniu {MAX_CITY_KM:.0f} km od punktu "
            f"(najbliższe: {city}, {dist:.0f} km). Wybierz miasto z bazy treningowej."
        )
    return city, clat, clon, dist


def load_training_slice(lat: float, lon: float, years: int) -> tuple[dict, pd.DataFrame]:
    """Godzinowe wiersze jednego miasta z tej samej bazy, na której uczą się modele."""
    path = training_csv_path()
    if not path.is_file():
        raise TrainingSliceError(
            f"Brak pliku treningowego ({path.name}). Najpierw wytrenuj modele lub wgraj CSV."
        )

    years = max(1, min(int(years), 5))
    raw = pd.read_csv(path, parse_dates=["time"])
    if "pm2_5" not in raw.columns or "city" not in raw.columns:
        raise TrainingSliceError("Plik treningowy ma nieoczekiwany schemat (brak pm2_5 lub city).")

    city, clat, clon, dist = pick_nearest_city(lat, lon, raw)
    sub = raw.loc[raw["city"] == city].copy()
    sub["time"] = pd.to_datetime(sub["time"])
    sub = sub.sort_values("time").drop_duplicates("time", keep="last")

    end = sub["time"].max()
    start = end - pd.DateOffset(years=years)
    sub = sub.loc[sub["time"] >= start].reset_index(drop=True)

    for column in sub.columns.drop(["time", "city"]):
        sub[column] = pd.to_numeric(sub[column], errors="coerce")

    meta = {
        "pm2_5_source": "pomiar GIOŚ (baza treningowa)",
        "weather_source": "archiwum ERA5 (Open-Meteo, jak przy treningu)",
        "dataset_file": path.name,
        "city": city,
        "latitude": clat,
        "longitude": clon,
        "distance_km": round(dist, 1),
        "years": years,
        "period_start": sub["time"].min().date().isoformat() if len(sub) else None,
        "period_end": sub["time"].max().date().isoformat() if len(sub) else None,
        "n_rows": int(len(sub)),
    }
    if len(sub) < 500:
        raise TrainingSliceError(
            f"Za mało wierszy dla {city} w ostatnich {years} latach ({len(sub)})."
        )
    return meta, sub


def slice_meta_public(meta: dict) -> dict:
    """Metadane do UI — bez ścieżek systemowych."""
    return {key: meta.get(key) for key in meta if key != "csv_path"}