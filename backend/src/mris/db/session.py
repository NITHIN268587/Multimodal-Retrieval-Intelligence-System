from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from mris.core.config import Settings, get_settings
from mris.db.models import Base


class DatabaseManager:
    """Async SQLAlchemy engine and session lifecycle manager."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_local_dirs()
        self.engine: AsyncEngine = create_async_engine(
            self.settings.effective_database_url,
            echo=False,
            pool_pre_ping=True,
        )
        self.session_factory = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

    async def create_tables(self) -> None:
        """Create schema tables if missing."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def health_check(self) -> bool:
        """Check relational DB connectivity."""
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except (SQLAlchemyError, OSError):
            return False

    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield an async session."""
        async with self.session_factory() as db_session:
            yield db_session

    async def close(self) -> None:
        """Dispose connection pool."""
        await self.engine.dispose()
