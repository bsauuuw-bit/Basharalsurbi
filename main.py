from contextlib import asynccontextmanager
import logging
import mimetypes
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.auth import (
    get_current_user,
    validate_auth_secret_on_startup,
)
from app.core.gemini_engine import GeminiEngine
from app.database.db_connection import (
    close_database,
    initialize_database,
)
from app.database.schema import User
from app.routers import auth, conversations


logger = logging.getLogger(__name__)


# المجلد الرئيسي للمشروع: BASHAR IA
PROJECT_DIR = Path(__file__).resolve().parent

# مسارات الملفات والمجلدات
STATIC_DIR = PROJECT_DIR / "app" / "static"
TEMPLATES_DIR = PROJECT_DIR / "app" / "templates"
INDEX_FILE = TEMPLATES_DIR / "index.html"

# مجلد الصور والوسائط المولدة
GENERATED_MEDIA_DIR = PROJECT_DIR / "storage" / "generated"

# المجلد القديم للصور المولدة
LEGACY_GENERATED_MEDIA_DIR = STATIC_DIR / "generated"


# سياسة أمان المحتوى
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    # التحقق من مفتاح المصادقة
    validate_auth_secret_on_startup()

    # تهيئة قاعدة البيانات
    await initialize_database()

    # تهيئة محرك Gemini
    try:
        fastapi_app.state.gemini_engine = GeminiEngine()

    except Exception:
        logger.warning(
            "تعذر تهيئة GeminiEngine عند الإقلاع."
        )
        fastapi_app.state.gemini_engine = None

    try:
        yield

    finally:
        # إغلاق محرك الذكاء الاصطناعي
        engine = getattr(
            fastapi_app.state,
            "gemini_engine",
            None,
        )

        if engine is not None:
            await engine.close()

        # إغلاق اتصال قاعدة البيانات
        await close_database()


# إنشاء تطبيق FastAPI
app = FastAPI(
    title="BASHAR AI",
    lifespan=lifespan,
)


# ترويسات الحماية الأمنية
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)

    response.headers.setdefault(
        "X-Content-Type-Options",
        "nosniff",
    )

    response.headers.setdefault(
        "X-Frame-Options",
        "DENY",
    )

    response.headers.setdefault(
        "Referrer-Policy",
        "strict-origin-when-cross-origin",
    )

    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), microphone=(), geolocation=()",
    )

    response.headers.setdefault(
        "Content-Security-Policy",
        CONTENT_SECURITY_POLICY,
    )

    if (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto") == "https"
    ):
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )

    return response


# الملفات الثابتة
app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)


# تسجيل مسارات المصادقة والمحادثات
app.include_router(auth.router)
app.include_router(conversations.router)


# التحقق من مسار ملف المستخدم
def _resolve_user_media_file(
    base_root: Path,
    expected_folder: str,
    safe_filename: str,
) -> Path | None:

    base_dir = (
        base_root / expected_folder
    ).resolve()

    file_path = (
        base_dir / safe_filename
    ).resolve()

    # منع الخروج من مجلد المستخدم
    if (
        base_dir not in file_path.parents
        or not file_path.is_file()
    ):
        return None

    return file_path


# مسار عرض الصور والملفات المولدة المحمية
@app.get("/api/media/generated/{user_folder}/{filename}")
async def get_generated_media(
    user_folder: str,
    filename: str,
    current_user: User = Depends(get_current_user),
):

    # تحديد المجلد الخاص بالمستخدم الحالي
    expected_folder = f"u_{current_user.id}"

    # منع الوصول إلى مجلد مستخدم آخر
    if user_folder != expected_folder:
        raise HTTPException(
            status_code=403,
            detail="غير مصرح لك بالوصول إلى هذا الملف.",
        )

    # التحقق من اسم الملف
    safe_filename = Path(filename).name

    if (
        safe_filename != filename
        or not safe_filename
    ):
        raise HTTPException(
            status_code=400,
            detail="اسم ملف غير صالح.",
        )

    # البحث في المجلد الجديد
    file_path = _resolve_user_media_file(
        GENERATED_MEDIA_DIR,
        expected_folder,
        safe_filename,
    )

    # توافق مؤقت مع الملفات القديمة
    if file_path is None:
        file_path = _resolve_user_media_file(
            LEGACY_GENERATED_MEDIA_DIR,
            expected_folder,
            safe_filename,
        )

    # التحقق من وجود الملف
    if file_path is None:
        raise HTTPException(
            status_code=404,
            detail="الملف غير موجود.",
        )

    # تحديد نوع الملف
    media_type = (
        mimetypes.guess_type(file_path.name)[0]
        or "application/octet-stream"
    )

    return FileResponse(
        path=str(file_path),
        media_type=media_type,
    )


# الصفحة الرئيسية
@app.get("/")
async def serve_index():
    return FileResponse(INDEX_FILE)
