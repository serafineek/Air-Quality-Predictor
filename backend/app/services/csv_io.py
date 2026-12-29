"""Bezpieczne wczytywanie plików CSV z danymi pogodowymi (limit rozmiaru, szybki parser C, kontrola zakresu dat)."""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from fastapi import UploadFile

MAX_BYTES = 30 * 1024 * 1024
MAX_CLASSIFY_BYTES = 5 * 1024 * 1024
MAX_CLASSIFY_ROWS = 5000
MAX_COLUMNS = 80
MAX_SPAN_HOURS = 24 * 365 * 15  # max 15 lat (ochrona przed OOM bombą w pd.date_range)
MIN_VALID_YEAR = 1990
CHUNK_SIZE = 64 * 1024


class UploadTooLargeError(ValueError):
    """Raised when an uploaded file exceeds the configured byte cap."""


async def read_upload_limited(upload: UploadFile, max_bytes: int = MAX_BYTES) -> bytes:
    """Read UploadFile in chunks and abort immediately if size exceeds `max_bytes`."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            mb = max(1, max_bytes // (1024 * 1024))
            raise UploadTooLargeError(f"Plik jest za duży (maksymalnie {mb} MB).")
        chunks.append(chunk)
    return b"".join(chunks)


ALIASES = {
    "time": ["time", "datetime", "date", "data", "czas", "data_czas"],
    "temperature": ["temperature", "temperature_2m", "temp", "temperatura"],
    "humidity": ["humidity", "relative_humidity_2m", "wilgotnosc", "wilgotność"],
    "wind_speed": ["wind_speed", "wind_speed_10m", "wind", "wiatr", "predkosc_wiatru"],
    "pressure": ["pressure", "surface_pressure", "cisnienie", "ciśnienie"],
    "wind_direction": ["wind_direction", "wind_direction_10m", "kierunek_wiatru"],
    "precipitation": ["precipitation", "opady"],
    "cloud_cover": ["cloud_cover", "zachmurzenie"],
    "boundary_layer_height": ["boundary_layer_height", "blh", "warstwa_mieszania"],
    "shortwave_radiation": ["shortwave_radiation", "radiation", "promieniowanie"],
    "no2": ["no2", "nitrogen_dioxide", "dwutlenek_azotu"],
    "pm10": ["pm10", "pm_10"],
    "pm2_5": ["pm2_5", "pm25", "pm2.5", "pm_2_5"],
    "latitude": ["latitude", "lat", "szerokosc", "szerokość"],
    "longitude": ["longitude", "lon", "lng", "dlugosc", "długość"],
    "city": ["city", "miasto", "stacja", "station"],
}
REQUIRED = ["temperature", "humidity", "wind_speed", "pressure"]
NUMERIC = [k for k in ALIASES if k not in ("time", "city")]


def _detect_separator(sample: str) -> str:
    first_line = next((line for line in sample.splitlines() if line.strip()), "")
    counts = {sep: first_line.count(sep) for sep in (";", ",", "\t")}
    best_sep, best_count = max(counts.items(), key=lambda kv: kv[1])
    return best_sep if best_count > 0 else ","


def read_csv(content: bytes, max_rows: int | None = None) -> pd.DataFrame:
    """Parse CSV bytes fast using C engine (comma/semicolon/tab, decimal point or comma)."""
    if len(content) > MAX_BYTES:
        raise UploadTooLargeError("Plik jest za duży (maksymalnie 30 MB).")
    if b"\x00" in content[:4096]:
        raise ValueError("To nie wygląda na poprawny plik CSV.")
    for encoding in ("utf-8-sig", "cp1250"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Nie udało się odczytać kodowania pliku. Zapisz go jako UTF-8.")

    sep = _detect_separator(text[:4096])
    try:
        frame = pd.read_csv(
            io.StringIO(text),
            sep=sep,
            engine="c",
            dtype=str,
            nrows=max_rows,
            on_bad_lines="error",
        )
    except Exception as exc:  # noqa: BLE001
        raise ValueError("To nie wygląda na poprawny plik CSV.") from exc
    if frame.empty:
        raise ValueError("Plik CSV jest pusty.")
    if len(frame.columns) > MAX_COLUMNS:
        raise ValueError(f"Plik CSV ma zbyt wiele kolumn (maks. {MAX_COLUMNS}).")
    return frame


def normalize(frame: pd.DataFrame, need_target: bool = False) -> pd.DataFrame:
    """Rename columns to canonical names and convert values to numbers."""
    lookup = {}
    for canonical, names in ALIASES.items():
        for name in names:
            lookup[name.lower()] = canonical
    renamed = {}
    for column in frame.columns:
        canonical = lookup.get(str(column).strip().lower())
        if canonical and canonical not in renamed.values():
            renamed[column] = canonical
    data = frame.rename(columns=renamed)[list(renamed.values())].copy()

    missing = [name for name in REQUIRED + (["pm2_5"] if need_target else []) if name not in data]
    if missing:
        raise ValueError(
            "Brakuje kolumn: " + ", ".join(missing) + ". Wymagane: temperature, humidity, "
            "wind_speed, pressure" + (", pm2_5, time" if need_target else "") + "."
        )
    for name in NUMERIC:
        if name in data:
            data[name] = pd.to_numeric(data[name].str.replace(",", ".", regex=False), errors="coerce")
    if "city" in data:
        data["city"] = data["city"].fillna("").astype(str).str.strip()
    if "time" in data:
        data["time"] = pd.to_datetime(data["time"], errors="coerce")
    elif need_target:
        raise ValueError("Do treningu potrzebna jest kolumna time (godzinowa data i czas).")
    return data


def training_frame(content: bytes) -> pd.DataFrame:
    """CSV -> frame in the format used by model training (hourly rows with pm2_5)."""
    data = normalize(read_csv(content), need_target=True).dropna(subset=["time"])
    if "city" in data and data["city"].replace("", pd.NA).notna().any():
        data["city"] = data["city"].replace("", "brak")
        key = ["city", "time"]
    else:
        data = data.drop(columns=["city"], errors="ignore")
        key = ["time"]
    data = data.sort_values(key).drop_duplicates(key)
    if len(data) < 500:
        raise ValueError("W pliku jest za mało wierszy (potrzeba co najmniej 500 godzin).")

    max_year = datetime.now().year + 2
    years = data["time"].dt.year
    if (years < MIN_VALID_YEAR).any() or (years > max_year).any():
        raise ValueError(f"Daty w kolumnie time muszą mieścić się w przedziale {MIN_VALID_YEAR}–{max_year}.")

    groups = data.groupby("city") if "city" in data else [(None, data)]
    for name, part in groups:
        span_hours = (part["time"].max() - part["time"].min()).total_seconds() / 3600.0
        if span_hours > MAX_SPAN_HOURS:
            where = f" dla miasta {name}" if name else ""
            raise ValueError(f"Zakres dat{where} jest zbyt szeroki (maksymalnie 15 lat).")
        step = part["time"].diff().dropna().median()
        if len(part) > 1 and step != pd.Timedelta(hours=1):
            where = f" dla miasta {name}" if name else ""
            raise ValueError(f"Dane muszą być godzinowe{where}: jeden wiersz na godzinę.")
    for name in ["wind_direction", "precipitation", "cloud_cover", "boundary_layer_height",
                 "shortwave_radiation", "no2", "pm10"]:
        if name not in data:
            data[name] = float("nan")
    return data.reset_index(drop=True)
