"""Lookup, path validation, and mtime-cached loading of trained models."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import joblib
from sqlalchemy.orm import Session

from app.config import settings
from app.models.training import TrainingRun
from app.models.user import User

_BUNDLE_CACHE_MAX = 4
_bundle_cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()


def safe_model_path(raw_path: str) -> Path:
    """Resolve `raw_path` and verify it stays strictly inside `settings.MODELS_DIR`."""
    models_root = Path(settings.MODELS_DIR).resolve()
    target = Path(raw_path).resolve()
    if not target.is_relative_to(models_root):
        raise ValueError("Ścieżka modelu wykracza poza dozwolony katalog modeli.")
    return target


def latest_runs(db: Session) -> list[TrainingRun]:
    """Models from the most recent training batch of any administrator (empty if none)."""
    admin_runs = db.query(TrainingRun).join(User, User.id == TrainingRun.user_id).filter(
        User.is_admin.is_(True)
    )
    newest = admin_runs.order_by(TrainingRun.created_at.desc(), TrainingRun.id.desc()).first()
    if newest is None:
        return []
    return admin_runs.filter(TrainingRun.batch_id == newest.batch_id).order_by(TrainingRun.id).all()


def best_run(runs: list[TrainingRun]) -> TrainingRun:
    """Best model by the mean of test F1 and cross-validation F1 (stability counts too)."""

    def score(run: TrainingRun) -> float:
        test_f1 = run.metrics["f1"]
        cv = run.metrics.get("cv_f1_mean")
        return (test_f1 + cv) / 2 if cv is not None else test_f1

    return max(runs, key=lambda run: (score(run), run.metrics["accuracy"]))


def load_bundle_path(raw_path: str) -> dict:
    """Load a validated .joblib bundle with bounded mtime caching."""
    target = safe_model_path(raw_path)
    mtime = target.stat().st_mtime
    key = str(target)
    cached = _bundle_cache.get(key)
    if cached and cached[0] == mtime:
        _bundle_cache.move_to_end(key)
        return cached[1]
    bundle = joblib.load(target)
    _bundle_cache[key] = (mtime, bundle)
    _bundle_cache.move_to_end(key)
    while len(_bundle_cache) > _BUNDLE_CACHE_MAX:
        _bundle_cache.popitem(last=False)
    return bundle


def load_bundle(run: TrainingRun) -> dict:
    """Load the saved model bundle; raises FileNotFoundError/OSError/ValueError if invalid."""
    return load_bundle_path(run.model_path)
