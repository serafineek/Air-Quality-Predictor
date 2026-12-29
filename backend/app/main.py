"""FastAPI application entry point for the Air Quality Predictor backend."""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import text
from starlette.middleware.base import BaseHTTPMiddleware

from app import models  # noqa: F401  (rejestruje tabele w metadanych)
from app.config import settings
from app.database import Base, SessionLocal, engine
from app.routers import admin, air, auth, data, geo, ml, user
from app.services.notifications import notification_loop
from app.services.retraining import retraining_loop

logger = logging.getLogger(__name__)

CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: https://*.tile.openstreetmap.org; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "object-src 'none'"
)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers and no-store caching for API responses (also covers single-container Azure)."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
        response.headers.setdefault("Content-Security-Policy", CSP_HEADER)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, private"
        return response


def ensure_columns() -> None:
    """create_all nie dodaje kolumn do istniejących tabel, więc dodajemy brakujące ręcznie."""
    wanted = {
        "users": {
            "token_version": "INTEGER NOT NULL DEFAULT 1",
            "is_admin": "BOOLEAN NOT NULL DEFAULT 0",
            "email_verified": "BOOLEAN NOT NULL DEFAULT 0",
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
    """Ensure configured ADMIN_EMAILS are promoted safely (verified-only in production)."""
    from app.models.user import User

    db = SessionLocal()
    try:
        if settings.admin_emails:
            q = db.query(User).filter(User.email.in_(settings.admin_emails))
            if settings.is_production and settings.smtp_configured:
                q = q.filter(User.email_verified.is_(True))
            for user_row in q.all():
                user_row.is_admin = True
        # W trybie deweloperskim, jeśli baza ma konta bez żadnego admina, awansuj najstarsze.
        # W produkcji nigdy nie awansujemy automatycznie przypadkowego konta.
        if not settings.is_production and db.query(User).filter(User.is_admin.is_(True)).first() is None:
            oldest = db.query(User).order_by(User.id).first()
            if oldest is not None:
                oldest.is_admin = True
        db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate production security settings, migrate tables and start background tasks."""
    if settings.is_production and settings.is_weak_secret:
        raise RuntimeError(
            "BŁĄD KONFIGURACJI: w trybie produkcyjnym (ENV=production) ustaw silny SECRET_KEY "
            "(co najmniej 32 losowe znaki, np. `openssl rand -hex 32`)."
        )
    Path(settings.MODELS_DIR).mkdir(parents=True, exist_ok=True)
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
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# Register routers
app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(data.router)
app.include_router(user.router)
app.include_router(geo.router)
app.include_router(air.router)
app.include_router(ml.router)


@app.get("/healthz", tags=["Health"])
@app.get("/api/health", tags=["Health"])
def health():
    """Health-check endpoint for Docker and Azure probes."""
    return {"status": "ok", "app": "Air Quality Predictor API", "version": "0.1.0"}


# Tryb jedno-kontenerowy (Azure Container Apps / App Service): serwowanie zbudowanego SPA z STATIC_DIR.
_static_root = Path(settings.STATIC_DIR).resolve() if settings.STATIC_DIR else None
_index_html = (_static_root / "index.html") if _static_root else None

if _static_root and _index_html and _index_html.is_file():

    @app.get("/", include_in_schema=False)
    def serve_root():
        return FileResponse(
            _index_html,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
        )

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if (
            full_path.startswith("api/")
            or full_path in ("api", "docs", "redoc", "openapi.json")
        ):
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = (_static_root / full_path).resolve()
        if candidate.is_relative_to(_static_root) and candidate.is_file():
            headers = (
                {"Cache-Control": "public, max-age=31536000, immutable"}
                if full_path.startswith("assets/")
                else {"Cache-Control": "public, max-age=3600"}
            )
            return FileResponse(candidate, headers=headers)
        return FileResponse(
            _index_html,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
        )

else:

    @app.get("/", tags=["Health"])
    def root():
        """Health-check endpoint when frontend is served separately (Nginx/Vite)."""
        return {"status": "ok", "app": "Air Quality Predictor API", "version": "0.1.0"}
