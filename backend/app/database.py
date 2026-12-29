"""SQLAlchemy database engine, session factory, and declarative base."""

import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

_ALLOWED_JOURNAL_MODES = {"WAL", "DELETE", "TRUNCATE", "PERSIST", "MEMORY"}
_SQLITE_JOURNAL_MODE = os.getenv("SQLITE_JOURNAL_MODE", "WAL").strip().upper()
if _SQLITE_JOURNAL_MODE not in _ALLOWED_JOURNAL_MODES:
    _SQLITE_JOURNAL_MODE = "WAL"

# Ensure parent directory exists for SQLite paths (e.g. /app/data or /home/data on Azure App Service)
connect_args = {}
if settings.DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False
    connect_args["timeout"] = 10
    if ":memory:" not in settings.DATABASE_URL:
        raw_path = settings.DATABASE_URL.replace("sqlite:///", "", 1)
        if raw_path:
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)

if settings.DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _configure_sqlite(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute(f"PRAGMA journal_mode={_SQLITE_JOURNAL_MODE}")
            cursor.execute("PRAGMA synchronous=NORMAL")
        except Exception:
            # Na udziałach sieciowych (np. SMB Azure Files) WAL może nie być wspierany — fallback do domyślnego trybu.
            pass
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
    pass


def get_db():
    """Yield a database session and ensure it is closed after use."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
