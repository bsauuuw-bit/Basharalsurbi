import os
from pathlib import Path
from typing import AsyncGenerator
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

os.environ.setdefault("APP_ENV", "test")

import main as app_main
from app.core.rate_limit import rate_limiter
from app.database.db_connection import Base, _configure_sqlite_pragmas, get_db

@pytest.fixture(autouse=True)
def reset_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()

@pytest_asyncio.fixture()
async def test_session_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_bashar_ai.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}", connect_args={"timeout": 30})
    _configure_sqlite_pragmas(engine.sync_engine)
    from app.database import schema  # noqa: F401
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)
    media_root = tmp_path / "generated"
    media_root.mkdir(parents=True, exist_ok=True)
    if hasattr(app_main, "GENERATED_MEDIA_DIR"):
        monkeypatch.setattr(app_main, "GENERATED_MEDIA_DIR", media_root)
    async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session
    app_main.app.dependency_overrides[get_db] = _override_get_db
    try:
        yield session_factory, media_root
    finally:
        app_main.app.dependency_overrides.clear()
        await engine.dispose()

@pytest_asyncio.fixture()
async def client(test_session_factory) -> AsyncGenerator[AsyncClient, None]:
    transport = ASGITransport(app=app_main.app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac
