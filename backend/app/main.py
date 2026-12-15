"""FastAPI application entry point for the Air Quality Predictor backend."""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import text
from fastapi.middleware.cors import CORSMiddleware

from app.database import engine, Base
from app.routers import admin, air, auth, dashboard, data, geo, ml, user
from app.services.notifications import notification_loop
from app.services.retraining import retraining_loop
from app import models  # noqa: F401  (rejestruje tabele w metadanych)


def ensure_columns() -> None:
    """create_all nie dodaje kolumn do istniejących tabel, więc dodajemy brakujące ręcznie."""
    wanted = {
        "users": {
            "is_admin": "BOOLEAN NOT NULL DEFAULT 0",
            "notify_enabled": "BOOLEAN NOT NULL DEFAULT 0",
            "notify_period": "VARCHAR(10) NOT NULL DEFAULT 'evening'",
            "notify_last_sent": "VARCHAR(20)",
        },
        "training_runs": {"details": "JSON"},
    }
    with engine.begin() as connection:
        for table, columns in wanted.items():
            existing = {row[1] for row in connection.execute(text(f"PRAGMA table_info({table})"))}
            if not existing:
                continue
            for name, ddl in columns.items():
                if name not in existing:
                    connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))


def ensure_admin() -> None:
    """Make sure the system has an administrator (ADMIN_EMAILS, else the oldest account)."""
    from app.config import settings
    from app.database import SessionLocal
    from app.models.user import User

    db = SessionLocal()
    try:
        if settings.admin_emails:
            for user in db.query(User).filter(User.email.in_(settings.admin_emails)):
                user.is_admin = True
        if db.query(User).filter(User.is_admin.is_(True)).first() is None:
            oldest = db.query(User).order_by(User.id).first()
            if oldest is not None:
                oldest.is_admin = True
        db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create tables, migrate columns and start the e-mail notification loop."""
    Base.metadata.create_all(bind=engine)
    ensure_columns()
    ensure_admin()
    task = asyncio.create_task(notification_loop())
    retrain_task = asyncio.create_task(retraining_loop())
    yield
    task.cancel()
    retrain_task.cancel()


app = FastAPI(
    title="Air Quality Predictor API",
    description="Inteligentny system prognozowania jakości powietrza i smogu",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(data.router)
app.include_router(user.router)
app.include_router(geo.router)
app.include_router(air.router)
app.include_router(ml.router)
app.include_router(dashboard.router)


@app.get("/", tags=["Health"])
def root():
    """Health-check endpoint."""
    return {
        "status": "ok",
        "app": "Air Quality Predictor API",
        "version": "0.1.0",
    }
