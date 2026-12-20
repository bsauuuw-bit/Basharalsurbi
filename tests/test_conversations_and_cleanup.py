from pathlib import Path
import pytest

from app.routers import conversations as conv_router


class _FailingEngine:
    async def generate_response(self, messages, system_instruction=None):
        raise RuntimeError("secret-provider-stacktrace-detail")

    async def describe_image_for_generation(
        self, image_bytes, mime_type="image/jpeg", user_prompt=""
    ):
        raise RuntimeError("secret-vision-error")

    async def generate_or_edit_image(
        self, prompt, reference_image_bytes=None, reference_mime_type="image/jpeg"
    ):
        raise RuntimeError("secret-image-error")

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_conversation_crud_search_and_limit(client):
    reg = await client.post(
        "/api/auth/register",
        json={"username": "conv_user_1", "password": "StrongPassword123!"},
    )
    assert reg.status_code in (200, 201)

    created = await client.post("/api/conversations/", json={"title": "مشروع بشير"})
    assert created.status_code == 201
    conv_id = created.json()["id"]

    renamed = await client.patch(
        f"/api/conversations/{conv_id}", json={"title": "تحديث العنوان"}
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "تحديث العنوان"

    listed = await client.get("/api/conversations/?q=تحديث&limit=10")
    assert listed.status_code == 200
    assert any(item["id"] == conv_id for item in listed.json())

    bad_limit = await client.get("/api/conversations/?limit=500")
    assert bad_limit.status_code == 422


@pytest.mark.asyncio
async def test_conversation_owner_isolation(client, test_session_factory):
    reg_a = await client.post(
        "/api/auth/register",
        json={"username": "owner_a", "password": "StrongPassword123!"},
    )
    assert reg_a.status_code in (200, 201)
    conv_a = await client.post("/api/conversations/", json={"title": "خاصة بـ A"})
    assert conv_a.status_code == 201
    conv_a_id = conv_a.json()["id"]

    await client.post("/api/auth/logout")

    reg_b = await client.post(
        "/api/auth/register",
        json={"username": "owner_b", "password": "StrongPassword123!"},
    )
    assert reg_b.status_code in (200, 201)

    assert (await client.get(f"/api/conversations/{conv_a_id}")).status_code == 404
    assert (await client.delete(f"/api/conversations/{conv_a_id}")).status_code == 404


@pytest.mark.asyncio
async def test_ask_hides_internal_502_details(client, monkeypatch):
    reg = await client.post(
        "/api/auth/register",
        json={"username": "err_user", "password": "StrongPassword123!"},
    )
    assert reg.status_code in (200, 201)
    conv = await client.post("/api/conversations/", json={"title": "اختبار 502"})
    assert conv.status_code == 201
    conv_id = conv.json()["id"]

    monkeypatch.setattr(
        conv_router, "get_gemini_engine", lambda request: _FailingEngine()
    )
    resp = await client.post(
        f"/api/conversations/{conv_id}/ask", json={"content": "مرحباً"}
    )
    assert resp.status_code == 502
    assert "secret-provider-stacktrace-detail" not in resp.json().get("detail", "")


@pytest.mark.asyncio
async def test_delete_conversation_cleans_only_its_media(
    client, test_session_factory, monkeypatch, tmp_path: Path
):
    _, media_root = test_session_factory
    monkeypatch.setattr(conv_router, "GENERATED_IMAGES_DIR", media_root)
    monkeypatch.setattr(
        conv_router, "LEGACY_GENERATED_IMAGES_DIR", tmp_path / "legacy_generated"
    )

    reg = await client.post(
        "/api/auth/register",
        json={"username": "media_cleaner", "password": "StrongPassword123!"},
    )
    assert reg.status_code in (200, 201)
    user_id = reg.json()["id"]

    user_dir = media_root / f"u_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    file_to_delete = user_dir / "luxury_delete_me.png"
    file_to_keep = user_dir / "luxury_keep_me.png"
    file_to_delete.write_bytes(b"png-delete")
    file_to_keep.write_bytes(b"png-keep")

    conv_del = (
        await client.post("/api/conversations/", json={"title": "للحذف"})
    ).json()["id"]
    conv_keep = (
        await client.post("/api/conversations/", json={"title": "للإبقاء"})
    ).json()["id"]

    await client.post(
        f"/api/conversations/{conv_del}/messages",
        json={
            "role": "assistant",
            "content": f"[IMAGE:/api/media/generated/u_{user_id}/luxury_delete_me.png]",
        },
    )
    await client.post(
        f"/api/conversations/{conv_keep}/messages",
        json={
            "role": "assistant",
            "content": f"[IMAGE:/api/media/generated/u_{user_id}/luxury_keep_me.png]",
        },
    )

    assert (await client.delete(f"/api/conversations/{conv_del}")).status_code == 200
    assert not file_to_delete.exists()
    assert file_to_keep.exists()