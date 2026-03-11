"""Database engine and session management with async SQLAlchemy."""

import logging
import os

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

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

engine = create_async_engine(
    db_url,
    echo=False,
    pool_size=10,
    max_overflow=20,
)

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
