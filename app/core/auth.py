import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from typing import Optional

from fastapi import Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.db_connection import get_db
from app.database.schema import User


logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "bashar_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 أيام
MIN_SECRET_LENGTH = 32
_PLACEHOLDER_SECRETS = {
    "",
    "changeme",
    "change-me",
    "secret",
    "auth_secret",
    "default_secret",
    "change-this-to-a-long-random-secret-key-at-least-32-chars",
}


def _get_app_env() -> str:
    raw = (
        os.getenv("APP_ENV")
        or os.getenv("ENVIRONMENT")
        or os.getenv("ENV")
        or "development"
    )
    return raw.strip().lower()


def _is_production_env() -> bool:
    return _get_app_env() in {"production", "prod", "live"}


def _is_weak_secret(secret: str) -> bool:
    normalized = secret.strip()
    if len(normalized) < MIN_SECRET_LENGTH:
        return True
    if normalized.lower() in _PLACEHOLDER_SECRETS:
        return True
    if normalized.lower().startswith("change-this"):
        return True
    return False


def _resolve_secret_key() -> tuple[str, bool]:
    """إرجاع (المفتاح، هل هو مؤقت). لا يطبع المفتاح مطلقاً."""
    configured = os.getenv("AUTH_SECRET", "").strip()
    if configured:
        return configured, False
    return secrets.token_hex(32), True


_SECRET_KEY, _USING_EPHEMERAL_SECRET = _resolve_secret_key()


def validate_auth_secret_on_startup() -> None:
    """التحقق من صلاحية AUTH_SECRET عند إقلاع التطبيق."""
    if _is_production_env():
        if _USING_EPHEMERAL_SECRET:
            raise RuntimeError(
                "AUTH_SECRET مطلوب في بيئة الإنتاج ولا يُسمح بمفتاح مؤقت."
            )
        if _is_weak_secret(_SECRET_KEY):
            raise RuntimeError(
                "AUTH_SECRET ضعيف أو افتراضي في بيئة الإنتاج؛ استخدم قيمة عشوائية بطول 32 حرفاً على الأقل."
            )
        return

    if _USING_EPHEMERAL_SECRET:
        logger.warning(
            "AUTH_SECRET غير مضبوط؛ تم توليد مفتاح جلسة مؤقت للتطوير المحلي فقط. ستُبطل الجلسات بعد إعادة التشغيل."
        )
    elif _is_weak_secret(_SECRET_KEY):
        logger.warning(
            "AUTH_SECRET قصير أو افتراضي في بيئة التطوير؛ يُنصح بقيمة عشوائية بطول 32 حرفاً على الأقل."
        )


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    iterations = 200_000
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    )
    return f"pbkdf2_sha256${iterations}${salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        )
        return hmac.compare_digest(digest.hex(), expected_hex)
    except Exception:
        return False


def create_session_token(user_id: int) -> str:
    payload = {
        "uid": user_id,
        "exp": int(time.time()) + SESSION_TTL_SECONDS,
    }
    raw_payload = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(raw_payload).decode("ascii").rstrip("=")
    sig = hmac.new(
        _SECRET_KEY.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_session_token(token: Optional[str]) -> Optional[int]:
    if not token or "." not in token:
        return None
    payload_b64, sig = token.rsplit(".", 1)
    expected_sig = hmac.new(
        _SECRET_KEY.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None

    padded = payload_b64 + "=" * (-len(payload_b64) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        uid = int(payload.get("uid", 0))
        exp = int(payload.get("exp", 0))
        if uid <= 0 or exp < int(time.time()):
            return None
        return uid
    except Exception:
        return None


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> User:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    user_id = verify_session_token(token)
    if user_id is None:
        raise HTTPException(status_code=401, detail="يرجى تسجيل الدخول أولاً.")

    result = await db.execute(
        select(User).where(User.id == user_id, User.is_active.is_(True))
    )
    user = result.scalar_one_or_none()
    if user is None:
        raise HTTPException(status_code=401, detail="الجلسة غير صالحة.")
    return user