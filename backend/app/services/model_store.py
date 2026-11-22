"""Lookup and loading of a user's trained models."""

import joblib
from sqlalchemy.orm import Session

from app.models.training import TrainingRun
from app.models.user import User


def latest_runs(db: Session) -> list[TrainingRun]:
    """Models from the most recent training batch of any administrator (empty if none).

    Only administrators train models; everyone else uses the models they produced.
    """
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


def load_bundle(run: TrainingRun) -> dict:
    """Load the saved model bundle; raises FileNotFoundError/OSError if the file is gone."""
    return joblib.load(run.model_path)
