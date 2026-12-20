import pytest
from app.core import auth as auth_core

@pytest.mark.asyncio
async def test_security_headers_present_on_index(client):
    response = await client.get("/")
    assert response.status_code == 200
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.headers.get("x-frame-options") == "DENY"
    assert response.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert "camera=()" in response.headers.get("permissions-policy", "")
    assert "default-src 'self'" in response.headers.get("content-security-policy", "")

def test_auth_secret_rejected_in_production_when_ephemeral(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr(auth_core, "_USING_EPHEMERAL_SECRET", True)
    monkeypatch.setattr(auth_core, "_SECRET_KEY", "a" * 64)
    with pytest.raises(RuntimeError):
        auth_core.validate_auth_secret_on_startup()

def test_auth_secret_rejected_in_production_when_weak(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr(auth_core, "_USING_EPHEMERAL_SECRET", False)
    monkeypatch.setattr(auth_core, "_SECRET_KEY", "change-this-short-secret")
    with pytest.raises(RuntimeError):
        auth_core.validate_auth_secret_on_startup()

def test_auth_secret_accepted_in_production_when_strong(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr(auth_core, "_USING_EPHEMERAL_SECRET", False)
    monkeypatch.setattr(auth_core, "_SECRET_KEY", "0123456789abcdef" * 4)
    auth_core.validate_auth_secret_on_startup()

@pytest.mark.asyncio
async def test_register_me_and_logout_flow(client):
    me_before = await client.get("/api/auth/me")
    assert me_before.status_code == 401
    reg = await client.post("/api/auth/register", json={"username": "bashar_test_1", "password": "StrongPassword123!"})
    assert reg.status_code in (200, 201)
    assert auth_core.SESSION_COOKIE_NAME in reg.cookies
    me_after = await client.get("/api/auth/me")
    assert me_after.status_code == 200
    assert me_after.json().get("username") == "bashar_test_1"
    logout = await client.post("/api/auth/logout")
    assert logout.status_code == 200
    me_logged_out = await client.get("/api/auth/me")
    assert me_logged_out.status_code == 401

@pytest.mark.asyncio
async def test_media_route_requires_auth_and_owner(client, test_session_factory):
    _, media_root = test_session_factory
    unauth = await client.get("/api/media/generated/u_1/sample.png")
    assert unauth.status_code == 401
    reg = await client.post("/api/auth/register", json={"username": "media_owner", "password": "StrongPassword123!"})
    assert reg.status_code in (200, 201)
    user_id = reg.json().get("id")
    assert user_id is not None
    user_dir = media_root / f"u_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    (user_dir / "sample.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    ok = await client.get(f"/api/media/generated/u_{user_id}/sample.png")
    assert ok.status_code == 200
    other_id = int(user_id) + 999
    forbidden = await client.get(f"/api/media/generated/u_{other_id}/sample.png")
    assert forbidden.status_code == 403
    traversal = await client.get(f"/api/media/generated/u_{user_id}/..%2Fsecret.txt")
    assert traversal.status_code in (400, 404)
