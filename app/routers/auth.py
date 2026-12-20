
import os

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.core.rate_limit import client_ip, rate_limiter
from app.database.db_connection import get_db
from app.database.schema import User


router = APIRouter(prefix="/api/auth", tags=["Auth"])


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=80)
    password: str = Field(min_length=6, max_length=128)

    @field_validator("username", mode="before")
    @classmethod
    def normalize_username(cls, value):
        if isinstance(value, str):
            return value.strip().lower()
        return value


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("username", mode="before")
    @classmethod
    def normalize_username(cls, value):
        if isinstance(value, str):
            return value.strip().lower()
        return value


class UserResponse(BaseModel):
    id: int
    username: str

    model_config = ConfigDict(from_attributes=True)


def _cookie_secure_enabled() -> bool:
    """
    تحديد خاصية Secure من إعدادات الخادم،
    وعدم الاعتماد على ترويسات يرسلها العميل.
    """

    configured = os.getenv("COOKIE_SECURE")

    if configured is not None:
        return configured.strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    app_env = (
        os.getenv("APP_ENV")
        or os.getenv("ENVIRONMENT")
        or os.getenv("ENV")
        or "development"
    ).strip().lower()

    return app_env in {"production", "prod", "live"}


def _set_session_cookie(
    response: Response,
    user_id: int,
) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=create_session_token(user_id),
        httponly=True,
        samesite="lax",
        secure=_cookie_secure_enabled(),
        max_age=SESSION_TTL_SECONDS,
        path="/",
    )


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=201,
)
async def register(
    data: RegisterRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    rate_limiter.check(
        f"auth:register:{client_ip(request)}",
        limit=5,
        window_seconds=60,
    )

    clean_username = data.username

    existing = await db.execute(
        select(User).where(User.username == clean_username)
    )

    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=409,
            detail="اسم المستخدم مستخدم مسبقاً.",
        )

    user = User(
        username=clean_username,
        password_hash=hash_password(data.password),
    )

    db.add(user)

    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()

        raise HTTPException(
            status_code=409,
            detail="اسم المستخدم مستخدم مسبقاً.",
        )

    await db.refresh(user)

    _set_session_cookie(response, user.id)

    return UserResponse.model_validate(user)


@router.post(
    "/login",
    response_model=UserResponse,
)
async def login(
    data: LoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    rate_limiter.check(
        f"auth:login:{client_ip(request)}",
        limit=10,
        window_seconds=60,
    )

    clean_username = data.username

    result = await db.execute(
        select(User).where(User.username == clean_username)
    )

    user = result.scalar_one_or_none()

    if user is None or not verify_password(
        data.password,
        user.password_hash,
    ):
        raise HTTPException(
            status_code=401,
            detail="اسم المستخدم أو كلمة المرور غير صحيحة.",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="الحساب معطّل.",
        )

    _set_session_cookie(response, user.id)

    return UserResponse.model_validate(user)


@router.post("/logout")
async def logout(response: Response):
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
    )

    return {"status": "success"}


@router.get(
    "/me",
    response_model=UserResponse,
)
async def me(
    current_user: User = Depends(get_current_user),
):
    return UserResponse.model_validate(current_user)
