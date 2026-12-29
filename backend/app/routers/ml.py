"""Machine learning router: train, compare and use air quality classifiers."""

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal, get_db
from app.dependencies import get_admin_user
from app.models.training import TrainingRun
from app.models.user import User
from app.schemas.ml import (
    PredictRequest,
    PredictResponse,
    TrainingBatchResponse,
    TrainJob,
    TrainRequest,
)
from app.services.air_quality import CLASS_KEYS, CLASS_LABELS
from app.services.csv_io import (
    MAX_BYTES,
    MAX_CLASSIFY_BYTES,
    MAX_CLASSIFY_ROWS,
    UploadTooLargeError,
    normalize,
    read_csv,
    read_upload_limited,
    training_frame,
)
from app.services.features import FEATURES, row_from_values
from app.services.ml import (
    ALGORITHM_LABELS,
    DEFAULT_MODELS,
    class_probabilities,
    explain_prediction,
    train_models,
)
from app.services import retraining
from app.services.model_store import best_run as _best_run
from app.services.model_store import latest_runs as _latest_runs
from app.services.model_store import load_bundle_path, safe_model_path
from app.services.openmeteo import TRAINING_YEARS, OpenMeteoError, fetch_history_frame
from app.services.rate_limit import check_rate_limit

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/ml", tags=["Modele ML"])

KEEP_BATCHES = 3  # tyle ostatnich serii treningowych zostaje na dysku
_train_start_lock = asyncio.Lock()


def _to_batch_response(runs: list[TrainingRun]) -> dict:
    first = runs[0]
    return {
        "batch_id": first.batch_id,
        "created_at": first.created_at,
        "city": first.city,
        "latitude": first.latitude,
        "longitude": first.longitude,
        "dataset": first.dataset_info,
        "models": [
            {
                "algorithm": run.algorithm,
                "label": ALGORITHM_LABELS[run.algorithm],
                "params": run.params,
                "metrics": run.metrics,
                "feature_importance": run.feature_importance,
                "details": run.details,
                "seconds": (run.details or {}).get("seconds"),
            }
            for run in runs
        ],
        "best_algorithm": _best_run(runs).algorithm,
    }


def _prune_old_batches(db: Session, user_id: int) -> None:
    batches = (
        db.query(TrainingRun.batch_id, func.max(TrainingRun.created_at).label("ts"))
        .filter(TrainingRun.user_id == user_id)
        .group_by(TrainingRun.batch_id)
        .order_by(desc("ts"))
        .all()
    )
    for batch_id, _ in batches[KEEP_BATCHES:]:
        old_runs = (
            db.query(TrainingRun)
            .filter(TrainingRun.user_id == user_id, TrainingRun.batch_id == batch_id)
            .all()
        )
        for run in old_runs:
            if run.model_path:
                try:
                    safe_model_path(run.model_path).unlink(missing_ok=True)
                except ValueError:
                    pass
            db.delete(run)
        if old_runs and old_runs[0].model_path:
            try:
                safe_model_path(old_runs[0].model_path).parent.rmdir()
            except (OSError, ValueError):
                pass
    db.commit()


JOBS: dict[str, dict] = {}
JOB_TTL_SECONDS = 3600


def _drop_old_jobs() -> None:
    now = time.time()
    for job_id in [k for k, v in JOBS.items() if now - v["updated"] > JOB_TTL_SECONDS]:
        JOBS.pop(job_id, None)


def _set_job(job_id: str, **fields) -> None:
    JOBS[job_id].update(fields, updated=time.time())


def _save_batch(user_id: int, payload: TrainRequest, outcome: dict) -> None:
    batch_id = uuid.uuid4().hex
    target_dir = Path(settings.MODELS_DIR) / str(user_id) / batch_id
    target_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.utcnow()

    db = SessionLocal()
    try:
        for item in outcome["models"]:
            path = target_dir / f"{item['algorithm']}.joblib"
            joblib.dump(
                {
                    "model": item["estimator"],
                    "features": FEATURES,
                    "medians": outcome["medians"],
                    "background": outcome["background"],
                },
                path,
                compress=3,
            )
            details = dict(item["details"], seconds=item["seconds"])
            db.add(
                TrainingRun(
                    user_id=user_id,
                    batch_id=batch_id,
                    algorithm=item["algorithm"],
                    city=payload.city,
                    latitude=payload.latitude,
                    longitude=payload.longitude,
                    params=item["params"],
                    metrics=item["metrics"],
                    feature_importance=item["feature_importance"],
                    dataset_info=outcome["dataset"],
                    details=details,
                    model_path=str(path),
                    created_at=created_at,
                )
            )
        db.commit()
        _prune_old_batches(db, user_id)
    finally:
        db.close()


async def _run_training(
    job_id: str, user_id: int, payload: TrainRequest, frame=None
) -> None:
    loop = asyncio.get_running_loop()

    def progress(message: str, fraction: float) -> None:
        # wywoływane z wątku roboczego
        loop.call_soon_threadsafe(
            partial(_set_job, job_id, message=message, progress=round(0.1 + 0.88 * fraction, 3))
        )

    try:
        if frame is None:
            _set_job(job_id, message="Pobieram kilka lat danych z Open-Meteo", progress=0.02)
            frame = await fetch_history_frame(payload.latitude, payload.longitude, TRAINING_YEARS)
            frame["latitude"], frame["longitude"] = payload.latitude, payload.longitude
        _set_job(job_id, message="Przygotowuję cechy", progress=0.1)
        specs = (
            [(model.algorithm, model.params) for model in payload.models]
            or [(name, None) for name in DEFAULT_MODELS]
        )
        outcome = await run_in_threadpool(train_models, frame, specs, progress)
        _set_job(job_id, message="Zapisuję modele", progress=0.99)
        await run_in_threadpool(_save_batch, user_id, payload, outcome)
        _set_job(job_id, status="done", message="Gotowe", progress=1.0)
    except OpenMeteoError as exc:
        logger.warning("Open-Meteo training data failed: %s", exc)
        _set_job(
            job_id,
            status="error",
            error="Nie udało się pobrać danych historycznych z Open-Meteo. "
            "Spróbuj ponownie za chwilę lub wybierz inną lokalizację.",
        )
    except ValueError as exc:
        _set_job(job_id, status="error", error=str(exc))
    except Exception:  # noqa: BLE001 - zadanie w tle nie może zginąć po cichu
        logger.exception("Training job failed")
        _set_job(job_id, status="error", error="Trening nie powiódł się. Spróbuj ponownie.")


def _job_payload(job_id: str, job: dict) -> dict:
    return {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
        "error": job.get("error"),
    }


def _start_job(user_id: int, payload: TrainRequest, frame=None) -> dict:
    _drop_old_jobs()
    for job_id, job in JOBS.items():
        if job["user_id"] == user_id and job["status"] == "running":
            return _job_payload(job_id, job)

    job_id = uuid.uuid4().hex
    JOBS[job_id] = {
        "user_id": user_id,
        "status": "running",
        "progress": 0.0,
        "message": "Start",
        "updated": time.time(),
    }
    task = asyncio.create_task(_run_training(job_id, user_id, payload, frame))
    JOBS[job_id]["task"] = task  # referencja chroni zadanie przed zebraniem przez GC
    return _job_payload(job_id, JOBS[job_id])


@router.post(
    "/train",
    response_model=TrainJob,
    summary="Uruchom trening modeli na kilku latach danych (zadanie w tle)",
)
async def train(
    payload: TrainRequest,
    current_user: User = Depends(get_admin_user),
):
    """Start training in the background; poll GET /api/ml/train/{job_id} for progress."""
    check_rate_limit("ml_train", str(current_user.id), max_requests=5, window_seconds=900)
    return _start_job(current_user.id, payload)


@router.post(
    "/train-csv",
    response_model=TrainJob,
    summary="Trening na własnym pliku CSV (dane godzinowe z kolumną pm2_5)",
)
async def train_csv(
    file: UploadFile = File(...),
    models: str = Form("[]"),
    city: str = Form("Plik CSV"),
    current_user: User = Depends(get_admin_user),
):
    check_rate_limit("ml_train", str(current_user.id), max_requests=5, window_seconds=900)
    try:
        raw_bytes = await read_upload_limited(file, MAX_BYTES)
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))

    async with _train_start_lock:
        for job in JOBS.values():
            if job["user_id"] == current_user.id and job["status"] == "running":
                raise HTTPException(
                    status_code=409,
                    detail="Trening już trwa — poczekaj na jego zakończenie przed wgraniem nowego pliku.",
                )
        try:
            specs = json.loads(models)
            payload = TrainRequest(city=city[:100], latitude=0.0, longitude=0.0, models=specs)
            frame = await run_in_threadpool(training_frame, raw_bytes)
        except (ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        # Ten plik staje się bazą do automatycznego douczania (nowe pomiary są do niego dopisywane).
        await run_in_threadpool(retraining.save_base, frame, city[:100])
        return _start_job(current_user.id, payload, frame)


@router.get("/retraining", summary="Stan automatycznego douczania modeli")
def retraining_status(current_user: User = Depends(get_admin_user)):
    check_rate_limit("ml_retrain_status", str(current_user.id), max_requests=60, window_seconds=60)
    return retraining.status()


@router.post("/retraining/run", summary="Douczanie modeli teraz (zadanie w tle)")
async def retraining_run(current_user: User = Depends(get_admin_user)):
    check_rate_limit("ml_retrain_run", str(current_user.id), max_requests=3, window_seconds=900)
    retraining.try_start_now(current_user.id)
    await asyncio.sleep(0)
    return retraining.status()


@router.get(
    "/train/{job_id}",
    response_model=TrainJob,
    summary="Postęp treningu",
)
def train_status(job_id: str, current_user: User = Depends(get_admin_user)):
    job = JOBS.get(job_id)
    if job is None or job["user_id"] != current_user.id:
        raise HTTPException(status_code=404, detail="Nie znaleziono zadania treningu.")
    return _job_payload(job_id, job)


@router.get(
    "/models",
    response_model=TrainingBatchResponse | None,
    summary="Ostatnia seria wytrenowanych modeli użytkownika (lub null)",
)
def get_latest_models(
    current_user: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    runs = _latest_runs(db)
    return _to_batch_response(runs) if runs else None


@router.post(
    "/classify-csv",
    summary="Masowa klasyfikacja przypadków z pliku CSV",
)
async def classify_csv(
    file: UploadFile = File(...),
    algorithm: str | None = Form(None),
    current_user: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    check_rate_limit("ml_classify_csv", str(current_user.id), max_requests=15, window_seconds=300)
    runs = _latest_runs(db)
    if not runs:
        raise HTTPException(status_code=404, detail="Najpierw wytrenuj modele w zakładce Modele.")
    run = _best_run(runs) if not algorithm else next((r for r in runs if r.algorithm == algorithm), None)
    if run is None:
        raise HTTPException(status_code=404, detail="Ten algorytm nie był trenowany w ostatniej serii.")
    try:
        raw_bytes = await read_upload_limited(file, MAX_CLASSIFY_BYTES)
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))

    try:
        bundle = await run_in_threadpool(load_bundle_path, run.model_path)
    except (FileNotFoundError, OSError, ValueError):
        raise HTTPException(status_code=410, detail="Plik modelu nie istnieje. Wytrenuj modele ponownie.")

    try:
        data = await run_in_threadpool(
            lambda: normalize(read_csv(raw_bytes, max_rows=MAX_CLASSIFY_ROWS + 1))
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    total = len(data)
    data = data.head(MAX_CLASSIFY_ROWS)
    features = bundle.get("features") or FEATURES
    medians = bundle["medians"]
    now = datetime.now(ZoneInfo(settings.NOTIFY_TIMEZONE))

    def classify() -> tuple[list[dict], int]:
        rows, frames, skipped = [], [], 0
        for number, record in enumerate(data.to_dict("records"), start=2):
            values = {k: (None if pd.isna(v) else v) for k, v in record.items() if k != "time"}
            if any(values.get(name) is None for name in ("temperature", "humidity", "wind_speed", "pressure")):
                skipped += 1
                continue
            when = record.get("time")
            when = now if pd.isna(when) else when.to_pydatetime()
            frames.append(row_from_values(values, features, medians, when))
            rows.append({"row": number, "time": None if pd.isna(record.get("time")) else str(record["time"]), **{
                k: values.get(k) for k in ("temperature", "humidity", "wind_speed", "pressure")}})
        if not frames:
            return [], skipped
        probabilities = class_probabilities(bundle["model"], pd.concat(frames, ignore_index=True))
        for item, probs in zip(rows, probabilities):
            index = int(probs.argmax())
            item["predicted_class"] = CLASS_LABELS[index]
            item["predicted_key"] = CLASS_KEYS[index]
            for i, label in enumerate(CLASS_LABELS):
                item[f"p_{CLASS_KEYS[i]}"] = round(float(probs[i]), 4)
        return rows, skipped

    rows, skipped = await run_in_threadpool(classify)
    if not rows:
        raise HTTPException(status_code=400, detail="Żaden wiersz nie ma kompletnych danych pogodowych.")
    summary = {label: sum(1 for r in rows if r["predicted_class"] == label) for label in CLASS_LABELS}
    return {
        "algorithm": run.algorithm,
        "algorithm_label": ALGORITHM_LABELS[run.algorithm],
        "n_rows": len(rows),
        "n_skipped": skipped,
        "truncated": total > MAX_CLASSIFY_ROWS,
        "summary": summary,
        "rows": rows,
    }


@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Klasyfikacja jednego zestawu danych pogodowych",
)
def predict(
    payload: PredictRequest,
    current_user: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Classify manually entered weather with the user's latest trained model."""
    check_rate_limit("ml_predict", str(current_user.id), max_requests=20, window_seconds=60)
    runs = _latest_runs(db)
    if not runs:
        raise HTTPException(
            status_code=404,
            detail="Najpierw wytrenuj modele w zakładce Modele.",
        )

    if payload.algorithm is None:
        run = _best_run(runs)
    else:
        run = next((r for r in runs if r.algorithm == payload.algorithm), None)
        if run is None:
            raise HTTPException(
                status_code=404,
                detail="Ten algorytm nie był trenowany w ostatniej serii.",
            )

    try:
        bundle = load_bundle_path(run.model_path)
    except (FileNotFoundError, OSError, ValueError):
        raise HTTPException(
            status_code=410,
            detail="Plik modelu nie istnieje. Wytrenuj modele ponownie.",
        )

    values = payload.model_dump(exclude={"algorithm"})
    result = explain_prediction(bundle, values)
    index = result["predicted_index"]

    return {
        "algorithm": run.algorithm,
        "algorithm_label": ALGORITHM_LABELS[run.algorithm],
        "predicted_class": CLASS_LABELS[index],
        "predicted_key": CLASS_KEYS[index],
        "probabilities": result["probabilities"],
        "contributions": result["contributions"],
        "shap": result.get("shap"),
        "trained_for": run.city,
    }
