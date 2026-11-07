"""Database engine and session management with MySQL 8 primary and SQLite local fallback."""
import logging
from typing import Generator
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session
from backend.app.core.config import settings

logger = logging.getLogger("smartfood.db")


class Base(DeclarativeBase):
    pass


def _create_configured_engine():
    db_url = settings.DATABASE_URL
    if db_url.startswith("mysql"):
        try:
            test_engine = create_engine(
                db_url,
                pool_pre_ping=True,
                connect_args={"connect_timeout": 2},
            )
            with test_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Connected successfully to MySQL 8 database.")
            return test_engine, "mysql"
        except Exception as exc:
            if settings.AUTO_FALLBACK_SQLITE:
                logger.warning(
                    "MySQL connection failed (%s). Auto-falling back to local SQLite database: %s",
                    exc,
                    settings.SQLITE_FALLBACK_URL,
                )
                db_url = settings.SQLITE_FALLBACK_URL
            else:
                raise

    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    eng = create_engine(db_url, connect_args=connect_args, pool_pre_ping=True)
    if db_url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return eng, "sqlite" if db_url.startswith("sqlite") else "mysql"


engine, active_db_dialect = _create_configured_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

