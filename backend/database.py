"""Database engine and session management with async SQLAlchemy."""

import logging
import os
from urllib.parse import urlparse

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)
startup_status = {
    "database_ready": False,
    "database_error": None,
}

# Auto-fix: ensure DATABASE_URL uses asyncpg dialect (not psycopg2)
db_url = settings.DATABASE_URL
if db_url.startswith("postgresql://"):
    db_url = db_url.replace("postgresql://", "postgresql+asyncpg://", 1)

parsed_db_url = urlparse(db_url)
is_local_db = parsed_db_url.hostname in {"localhost", "127.0.0.1", None}
is_serverless = bool(os.getenv("VERCEL"))

connect_args = {
    "timeout": 15,
}
if is_serverless:
    connect_args["statement_cache_size"] = 0
if not is_local_db and "sslmode=" not in db_url:
    connect_args["ssl"] = "require"

engine_kwargs = {
    "echo": False,
    "pool_pre_ping": True,
    "connect_args": connect_args,
}
if is_serverless:
    engine_kwargs["poolclass"] = NullPool
else:
    engine_kwargs["pool_size"] = 5
    engine_kwargs["max_overflow"] = 5

engine = create_async_engine(db_url, **engine_kwargs)

AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncSession:
    """Dependency for FastAPI routes."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    """Initialize the database without crashing the whole app on failure."""
    from backend.models import Base

    try:
        async with engine.begin() as conn:
            if os.getenv("VERCEL"):
                await conn.execute(text("SELECT 1"))
                startup_status["database_ready"] = True
                startup_status["database_error"] = None
                logger.info("Database connectivity check passed in serverless mode")
                return

            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(Base.metadata.create_all)

        startup_status["database_ready"] = True
        startup_status["database_error"] = None
        logger.info("Database initialized with pgvector extension")
    except Exception as exc:
        startup_status["database_ready"] = False
        startup_status["database_error"] = str(exc)
        logger.exception("Database initialization failed; continuing startup")


def get_startup_status() -> dict[str, str | bool | None]:
    return dict(startup_status)
