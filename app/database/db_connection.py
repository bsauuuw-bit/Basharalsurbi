
import os
from pathlib import Path
from typing import AsyncGenerator

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.database.schema import Base


PROJECT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_DB_PATH = PROJECT_DIR / "storage" / "bashar_ai.db"

DEFAULT_DATABASE_URL = (
    f"sqlite+aiosqlite:///{DEFAULT_DB_PATH.as_posix()}"
)

DATABASE_URL = (
    os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL).strip()
    or DEFAULT_DATABASE_URL
)


def _configure_sqlite_pragmas(sync_engine) -> None:
    @event.listens_for(sync_engine, "connect")
    def _set_sqlite_pragma(
        dbapi_connection,
        _connection_record,
    ) -> None:
        cursor = dbapi_connection.cursor()

        try:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA busy_timeout=5000;")
            cursor.execute("PRAGMA foreign_keys=ON;")
        finally:
            cursor.close()


def _build_engine(database_url: str) -> AsyncEngine:
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"timeout": 30} if is_sqlite else {}

    engine = create_async_engine(
        database_url,
        echo=False,
        future=True,
        connect_args=connect_args,
    )

    if is_sqlite:
        _configure_sqlite_pragmas(engine.sync_engine)

    return engine


engine: AsyncEngine = _build_engine(DATABASE_URL)


AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session


async def initialize_database() -> None:
    if DATABASE_URL.startswith("sqlite"):
        DEFAULT_DB_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_database() -> None:
    await engine.dispose()
