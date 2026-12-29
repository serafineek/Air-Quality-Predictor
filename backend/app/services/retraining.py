"""Automatyczne douczanie modeli na coraz większym zbiorze.

Działanie:
1. Plik CSV, na którym administrator ostatnio trenował, zostaje na serwerze jako baza.
2. Co kilka godzin zbieramy świeże pomiary PM2.5 z najbliższych stacji GIOŚ (API trzyma
   tylko ostatnie ~3 doby, więc trzeba je gromadzić na bieżąco) dla miast z bazy.
3. Co RETRAIN_DAYS dni dokładamy do nich pogodę z Open-Meteo, łączymy z bazą i uczymy
   modele od nowa tym samym, stałym zestawem. Połączony zbiór staje się nową bazą.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from app.config import settings
from app.database import SessionLocal
from app.models.user import User
from app.services.gios import fetch_recent_pm25

logger = logging.getLogger(__name__)

COLLECT_EVERY = timedelta(hours=12)
MIN_NEW_HOURS = 24 * 7  # automatyczne douczanie dopiero po tygodniu nowych pomiarów
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed",
    "surface_pressure": "pressure",
    "wind_direction_10m": "wind_direction",
    "precipitation": "precipitation",
    "cloud_cover": "cloud_cover",
    "boundary_layer_height": "boundary_layer_height",
    "shortwave_radiation": "shortwave_radiation",
}

_lock = asyncio.Lock()
_running = False
_tasks: set[asyncio.Task] = set()
_status_meta_cache: dict[str, tuple[tuple[float, int] | None, dict]] = {}


def _dir() -> Path:
    path = Path(settings.MODELS_DIR).parent
    path.mkdir(parents=True, exist_ok=True)
    return path


def base_path() -> Path:
    return _dir() / "base_training.csv"


def obs_path() -> Path:
    return _dir() / "observations.csv"


def state_path() -> Path:
    return _dir() / "retraining_state.json"


def _load_state() -> dict:
    try:
        return json.loads(state_path().read_text())
    except (OSError, ValueError):
        return {}


def _save_state(**changes) -> None:
    state = _load_state()
    state.update(changes)
    state_path().write_text(json.dumps(state))


def _now() -> datetime:
    return datetime.utcnow()


def _parse(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def save_base(frame: pd.DataFrame, city: str) -> None:
    """Zapamiętuje plik treningowy jako bazę douczania (czyści zebrane wcześniej pomiary)."""
    data = frame.copy()
    if "city" not in data.columns:
        data["city"] = city
    data.to_csv(base_path(), index=False)
    obs_path().unlink(missing_ok=True)
    _save_state(base_saved=_now().isoformat(), last_retrain=_now().isoformat(), last_added=0)


def _read_base() -> pd.DataFrame | None:
    try:
        return pd.read_csv(base_path(), parse_dates=["time"])
    except (OSError, ValueError):
        return None


def _read_obs() -> pd.DataFrame:
    try:
        return pd.read_csv(obs_path(), parse_dates=["time"])
    except (OSError, ValueError):
        return pd.DataFrame(columns=["city", "latitude", "longitude", "time", "pm2_5", "no2", "pm10"])


def _places(base: pd.DataFrame) -> pd.DataFrame:
    """Miasta z bazy, dla których znamy współrzędne (bez nich nie ma jak szukać stacji)."""
    if not {"city", "latitude", "longitude"} <= set(base.columns):
        return pd.DataFrame(columns=["city", "latitude", "longitude"])
    places = base.dropna(subset=["latitude", "longitude"]).drop_duplicates("city")
    return places[["city", "latitude", "longitude"]]


def _to_base_time(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Czas lokalny (Warszawa) -> stały UTC+1, początek godziny (jak w danych treningowych)."""
    local = index.tz_localize("Europe/Warsaw", ambiguous="NaT", nonexistent="shift_forward")
    return local.tz_convert("Etc/GMT-1").tz_localize(None) - pd.Timedelta(hours=1)


def is_running() -> bool:
    return _running


def keep_task(task: asyncio.Task) -> None:
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


def _file_sig(path: Path) -> tuple[float, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime, st.st_size)
    except OSError:
        return None


def _base_summary() -> dict:
    sig = _file_sig(base_path())
    cached = _status_meta_cache.get("base")
    if cached and cached[0] == sig:
        return cached[1]
    base = _read_base()
    summary = {
        "has_base": base is not None,
        "base_rows": int(len(base)) if base is not None else 0,
        "base_until": base["time"].max().strftime("%Y-%m-%d") if base is not None and len(base) else None,
        "cities": sorted(_places(base)["city"].tolist()) if base is not None else [],
    }
    _status_meta_cache["base"] = (sig, summary)
    return summary


def _obs_count() -> int:
    sig = _file_sig(obs_path())
    cached = _status_meta_cache.get("obs")
    if cached and cached[0] == sig:
        return int(cached[1]["count"])
    count = int(len(_read_obs())) if sig is not None else 0
    _status_meta_cache["obs"] = (sig, {"count": count})
    return count


def status() -> dict:
    bs = _base_summary()
    state = _load_state()
    last_retrain = _parse(state.get("last_retrain"))
    next_due = last_retrain + timedelta(days=settings.RETRAIN_DAYS) if last_retrain else None
    return {
        "enabled": settings.RETRAIN_ENABLED,
        "every_days": settings.RETRAIN_DAYS,
        **bs,
        "new_hours": _obs_count(),
        "last_collect": state.get("last_collect"),
        "last_retrain": state.get("last_retrain"),
        "last_added": state.get("last_added", 0),
        "next_due": next_due.isoformat() if next_due else None,
        "running": _running,
        "message": state.get("message"),
    }


async def collect_observations() -> int:
    """Dopisuje świeże pomiary ze stacji GIOŚ dla miast z bazy. Zwraca liczbę nowych godzin."""
    async with _lock:
        base = _read_base()
        if base is None:
            return 0
        rows = []
        for place in _places(base).itertuples():
            recent = await fetch_recent_pm25(float(place.latitude), float(place.longitude))
            if not recent:
                continue
            data = recent["frame"]
            index = _to_base_time(data.index)
            rows.append(
                pd.DataFrame(
                    {
                        "city": place.city,
                        "latitude": place.latitude,
                        "longitude": place.longitude,
                        "time": index,
                        "pm2_5": data["pm2_5"].to_numpy(),
                        "no2": data["no2"].to_numpy() if "no2" in data else float("nan"),
                        "pm10": data["pm10"].to_numpy() if "pm10" in data else float("nan"),
                    }
                ).dropna(subset=["time"])
            )
        _save_state(last_collect=_now().isoformat())
        if not rows:
            return 0
        before = _read_obs()
        merged = pd.concat([before, *rows]).drop_duplicates(["city", "time"], keep="last")
        merged = merged.sort_values(["city", "time"])
        merged.to_csv(obs_path(), index=False)
        return len(merged) - len(before)


async def _archive_weather(lat: float, lon: float, start, end) -> pd.DataFrame | None:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": str(start),
        "end_date": str(end),
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "Etc/GMT-1",
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        for attempt in range(4):
            try:
                response = await client.get(ARCHIVE_URL, params=params)
                if response.status_code == 429:
                    await asyncio.sleep(15 * (attempt + 1))
                    continue
                response.raise_for_status()
                frame = pd.DataFrame(response.json()["hourly"])
                frame["time"] = pd.to_datetime(frame["time"])
                return frame.rename(columns=WEATHER_VARS)
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                logger.warning("Open-Meteo archiwum: %s", exc)
                await asyncio.sleep(5)
    return None


async def _merged_frame() -> tuple[pd.DataFrame, int] | None:
    """Baza + nowe pomiary z pogodą. Zwraca (ramka, liczba nowych godzin)."""
    base = _read_base()
    obs = _read_obs()
    if base is None or obs.empty:
        return None
    added = []
    for city, part in obs.groupby("city"):
        cutoff = base.loc[base["city"] == city, "time"].max()
        part = part[part["time"] > cutoff].dropna(subset=["pm2_5"])
        if part.empty:
            continue
        weather = await _archive_weather(
            float(part["latitude"].iloc[0]),
            float(part["longitude"].iloc[0]),
            part["time"].min().date(),
            part["time"].max().date(),
        )
        if weather is None:
            continue
        joined = part.merge(weather, on="time", how="inner").dropna(
            subset=["temperature", "humidity", "wind_speed", "pressure"]
        )
        if not joined.empty:
            added.append(joined)
    if not added:
        return None
    new = pd.concat(added)
    merged = pd.concat([base, new]).drop_duplicates(["city", "time"], keep="last")
    merged = merged.sort_values(["city", "time"]).reset_index(drop=True)
    return merged, len(new)


def _retain_unmerged_observations(merged: pd.DataFrame) -> None:
    """Zachowuje w observations.csv świeże pomiary, które jeszcze nie dostały pogody z archiwum ERA5."""
    obs = _read_obs()
    if obs.empty:
        return
    merged_max = merged.groupby("city")["time"].max().to_dict()
    cutoff_old = _now() - timedelta(days=30)
    keep_parts = []
    for city, part in obs.groupby("city"):
        city_max = merged_max.get(city)
        pending = part[part["time"] > city_max] if city_max is not None else part
        pending = pending[pending["time"] >= cutoff_old]
        if not pending.empty:
            keep_parts.append(pending)
    if keep_parts:
        pd.concat(keep_parts).sort_values(["city", "time"]).to_csv(obs_path(), index=False)
    else:
        obs_path().unlink(missing_ok=True)


async def retrain(user_id: int, min_hours: int = MIN_NEW_HOURS) -> bool:
    """Uczy stały zestaw modeli na bazie powiększonej o nowe pomiary. True, gdy się udało."""
    global _running
    async with _lock:
        _running = True
        try:
            built = await _merged_frame()
            if built is None or built[1] < min_hours:
                have = 0 if built is None else built[1]
                _save_state(message=f"Za mało nowych pomiarów ({have} godz., potrzeba {min_hours}).")
                return False
            frame, added = built
            from app.routers.ml import _save_batch  # lokalnie: unikamy cyklicznego importu
            from app.schemas.ml import TrainRequest
            from app.services.ml import DEFAULT_MODELS, train_models

            specs = [(name, None) for name in DEFAULT_MODELS]
            outcome = await asyncio.to_thread(train_models, frame, specs, None)
            cities = sorted(frame["city"].dropna().unique().tolist()) if "city" in frame.columns else []
            city_label = (
                f"{len(cities)} miast (GIOŚ)" if len(cities) > 2 else (", ".join(cities) or "Baza GIOŚ")
            )
            payload = TrainRequest(city=city_label, latitude=0.0, longitude=0.0)
            await asyncio.to_thread(_save_batch, user_id, payload, outcome)
            frame.to_csv(base_path(), index=False)  # powiększona baza na następny raz
            _retain_unmerged_observations(frame)
            _save_state(
                last_retrain=_now().isoformat(),
                last_added=int(added),
                message=f"Douczono na {len(frame)} godzinach (nowych: {added}).",
            )
            return True
        finally:
            _running = False


def _admin_id() -> int | None:
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.is_admin.is_(True)).order_by(User.id).first()
        return user.id if user else None
    finally:
        db.close()


async def run_now(user_id: int) -> None:
    global _running
    _running = True
    try:
        await collect_observations()
        ok = await retrain(user_id, min_hours=24)
        if not ok:
            logger.info("Douczanie ręczne: za mało nowych danych.")
    except Exception:  # noqa: BLE001 - zadanie w tle nie może zginąć po cichu
        logger.exception("Douczanie nie powiodło się")
        _save_state(message="Douczanie nie powiodło się, szczegóły w logach serwera.")
    finally:
        _running = False


def try_start_now(user_id: int) -> bool:
    """Atomically start manual retraining if idle; prevents duplicate task queuing."""
    global _running
    if _running or _lock.locked():
        return False
    _running = True
    task = asyncio.create_task(run_now(user_id))
    keep_task(task)
    return True


async def retraining_loop() -> None:
    if not settings.RETRAIN_ENABLED:
        return
    await asyncio.sleep(120)
    while True:
        try:
            state = _load_state()
            last_collect = _parse(state.get("last_collect"))
            if _read_base() is not None and (not last_collect or _now() - last_collect >= COLLECT_EVERY):
                await collect_observations()
            last_retrain = _parse(_load_state().get("last_retrain"))
            due = not last_retrain or _now() - last_retrain >= timedelta(days=settings.RETRAIN_DAYS)
            admin = _admin_id()
            if due and admin is not None and _read_base() is not None:
                await retrain(admin)
        except Exception:  # noqa: BLE001
            logger.exception("Pętla douczania")
        await asyncio.sleep(3600)
