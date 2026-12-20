import asyncio
from datetime import datetime, timezone
from io import BytesIO
import logging
from pathlib import Path
import re
from typing import Literal, Optional
from uuid import uuid4

from docx import Document
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import get_current_user
from app.core.gemini_engine import GeminiEngine
from app.core.rate_limit import client_ip, rate_limiter
from app.database.db_connection import get_db
from app.database.schema import Conversation, Message, User


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/conversations",
    tags=["Conversations"],
)

CONTEXT_WINDOW_LIMIT = 20
MAX_CONVERSATIONS_LIMIT = 200
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_EXTRACTED_CHARS = 30000
TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".py",
    ".log",
    ".html",
    ".xml",
}
ALLOWED_UPLOAD_EXTENSIONS = TEXT_EXTENSIONS | {".pdf", ".docx"}
IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

PROJECT_DIR = Path(__file__).resolve().parents[2]
GENERATED_IMAGES_DIR = PROJECT_DIR / "storage" / "generated"
LEGACY_GENERATED_IMAGES_DIR = PROJECT_DIR / "app" / "static" / "generated"

_MEDIA_URL_RE = re.compile(
    r"/(?:api/media|static)/generated/(u_\d+)/([A-Za-z0-9._-]+)"
)


def utc_now() -> datetime:
    """إرجاع وقت UTC بصيغة naive متوافقة مع أعمدة DateTime في قاعدة البيانات."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ==============================
# Request & Response Models
# ==============================

class ConversationCreate(BaseModel):
    title: str = Field(default="محادثة جديدة", min_length=1, max_length=200)


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class MessageCreate(BaseModel):
    role: Literal["user", "assistant"] = "user"
    content: str = Field(min_length=1, max_length=20000)


class AskRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20000)


class MessageResponse(BaseModel):
    id: int
    conversation_id: int
    role: str
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationResponse(BaseModel):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationDetailResponse(ConversationResponse):
    messages: list[MessageResponse] = Field(default_factory=list)


class AskResponse(BaseModel):
    conversation_id: int
    user_message: MessageResponse
    assistant_message: MessageResponse


# ==============================
# Helpers
# ==============================

def get_gemini_engine(request: Request) -> GeminiEngine:
    engine = getattr(request.app.state, "gemini_engine", None)
    if engine is None:
        try:
            engine = GeminiEngine()
            request.app.state.gemini_engine = engine
        except Exception:
            logger.exception("تعذر تهيئة محرك Gemini عند الطلب")
            raise HTTPException(
                status_code=503,
                detail="الخدمة غير متاحة مؤقتاً. يرجى المحاولة لاحقاً.",
            )
    return engine


async def get_conversation_or_404(
    db: AsyncSession,
    conversation_id: int,
    user_id: int,
) -> Conversation:
    result = await db.execute(
        select(Conversation).where(
            and_(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
        )
    )
    conversation = result.scalar_one_or_none()
    if conversation is None:
        raise HTTPException(status_code=404, detail="المحادثة غير موجودة")
    return conversation


def _normalize_history_rows(rows: list[Message]) -> list[dict]:
    normalized: list[dict] = []
    for row in rows:
        if row.role not in {"user", "assistant"}:
            continue
        if not isinstance(row.content, str):
            continue
        clean_text = row.content.strip()
        if not clean_text:
            continue
        normalized.append({"role": row.role, "content": clean_text})
    return normalized


async def build_conversation_context(
    db: AsyncSession,
    conversation_id: int,
    limit: int = CONTEXT_WINDOW_LIMIT,
    exclude_message_id: Optional[int] = None,
) -> list[dict]:
    stmt = select(Message).where(Message.conversation_id == conversation_id)
    if exclude_message_id is not None:
        stmt = stmt.where(Message.id != exclude_message_id)

    stmt = stmt.order_by(Message.id.desc()).limit(limit)
    history_result = await db.execute(stmt)
    rows = list(reversed(history_result.scalars().all()))
    return _normalize_history_rows(rows)


def _detect_image_format(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(
        (b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1", b"\xff\xd8\xff\xe2", b"\xff\xd8\xff\xdb")
    ):
        return "jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def _validate_image_bytes(ext: str, raw_bytes: bytes) -> str:
    if ext not in IMAGE_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail="صيغة الصورة غير مدعومة. الصيغ المدعومة: PNG, JPG, JPEG, WEBP.",
        )
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="ملف الصورة المرفق فارغ.")
    if len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="حجم الصورة يتجاوز الحد الأقصى المسموح (8 MB).",
        )

    detected = _detect_image_format(raw_bytes)
    if detected is None:
        raise HTTPException(
            status_code=400,
            detail="محتوى الصورة لا يطابق صيغة صورة حقيقية.",
        )

    if detected == "jpeg" and ext not in {".jpg", ".jpeg"}:
        raise HTTPException(
            status_code=400,
            detail="امتداد الصورة لا يطابق محتواها الفعلي.",
        )
    if detected != "jpeg" and ext != f".{detected}":
        raise HTTPException(
            status_code=400,
            detail="امتداد الصورة لا يطابق محتواها الفعلي.",
        )

    return IMAGE_MIME_TYPES[ext]


def _validate_document_bytes(ext: str, raw_bytes: bytes) -> None:
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="نوع الملف غير مدعوم. الأنواع المدعومة: PDF, DOCX, TXT, MD, CSV, JSON, PY, LOG, HTML, XML.",
        )
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="الملف المرفق فارغ.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="حجم الملف يتجاوز الحد الأقصى المسموح (10 MB).",
        )

    if ext == ".pdf" and not raw_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="ملف PDF غير صالح أو تالف.")
    if ext == ".docx" and not raw_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        raise HTTPException(status_code=400, detail="ملف DOCX غير صالح أو تالف.")

    if ext in TEXT_EXTENSIONS:
        if b"\x00" in raw_bytes:
            raise HTTPException(
                status_code=400,
                detail="الملف النصي يحتوي على بيانات ثنائية غير صالحة.",
            )
        try:
            raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail="تعذر قراءة الملف النصي بترميز UTF-8.",
            ) from exc


def _extract_text_sync(ext: str, raw_bytes: bytes) -> str:
    if ext in TEXT_EXTENSIONS:
        for encoding in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
            try:
                return raw_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise HTTPException(status_code=422, detail="تعذر فك ترميز الملف النصي.")

    if ext == ".pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        pages_text = [
            (page.extract_text() or "").strip()
            for page in reader.pages
            if (page.extract_text() or "").strip()
        ]
        return "\n\n".join(pages_text)

    if ext == ".docx":
        doc = Document(BytesIO(raw_bytes))
        paragraphs = [
            p.text.strip()
            for p in doc.paragraphs
            if p.text and p.text.strip()
        ]
        return "\n".join(paragraphs)

    raise HTTPException(status_code=415, detail="نوع الملف غير مدعوم.")


async def extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    ext = Path(filename or "").suffix.lower()
    _validate_document_bytes(ext, raw_bytes)
    return await asyncio.to_thread(_extract_text_sync, ext, raw_bytes)


def _save_image_bytes(
    image_bytes: bytes,
    mime_type: str,
    prefix: str = "design",
    user_id: Optional[int] = None,
) -> str:
    target_dir = GENERATED_IMAGES_DIR / f"u_{user_id}" if user_id is not None else GENERATED_IMAGES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    ext = ".jpg" if "jpeg" in mime_type or "jpg" in mime_type else ".webp" if "webp" in mime_type else ".png"
    filename = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}{ext}"
    file_path = target_dir / filename
    file_path.write_bytes(image_bytes)
    if user_id is not None:
        return f"/api/media/generated/u_{user_id}/{filename}"
    return f"/static/generated/{filename}"


def _delete_conversation_media_files(messages: list[Message], user_id: int) -> None:
    expected_folder = f"u_{user_id}"
    roots = [
        (GENERATED_IMAGES_DIR / expected_folder).resolve(),
        (LEGACY_GENERATED_IMAGES_DIR / expected_folder).resolve(),
    ]
    seen_paths: set[Path] = set()

    for msg in messages:
        for folder, filename in _MEDIA_URL_RE.findall(msg.content or ""):
            if folder != expected_folder:
                continue
            safe_name = Path(filename).name
            if safe_name != filename:
                continue
            for root in roots:
                candidate = (root / safe_name).resolve()
                if candidate in seen_paths:
                    continue
                seen_paths.add(candidate)
                if candidate.is_file() and candidate.is_relative_to(root):
                    try:
                        candidate.unlink()
                    except OSError:
                        logger.warning("تعذر حذف ملف المحادثة %s", safe_name)


# ==============================
# Endpoints
# ==============================

@router.get("/", response_model=list[ConversationResponse])
async def list_conversations(
    q: Optional[str] = Query(default=None, max_length=200),
    limit: int = Query(default=100, ge=1, le=MAX_CONVERSATIONS_LIMIT),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    clean_q = q.strip() if isinstance(q, str) else ""
    owner_filter = Conversation.user_id == current_user.id

    if clean_q:
        pattern = f"%{clean_q}%"
        stmt = (
            select(Conversation)
            .outerjoin(Message)
            .where(
                and_(
                    owner_filter,
                    or_(Conversation.title.ilike(pattern), Message.content.ilike(pattern)),
                )
            )
            .distinct()
            .order_by(Conversation.updated_at.desc())
            .limit(limit)
        )
    else:
        stmt = (
            select(Conversation)
            .where(owner_filter)
            .order_by(Conversation.updated_at.desc())
            .limit(limit)
        )

    result = await db.execute(stmt)
    return [ConversationResponse.model_validate(c) for c in result.scalars().all()]


@router.post("/", response_model=ConversationResponse, status_code=201)
async def create_conversation(
    data: ConversationCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    clean_title = data.title.strip() or "محادثة جديدة"
    conversation = Conversation(
        user_id=current_user.id,
        title=clean_title[:200],
    )
    db.add(conversation)
    await db.commit()
    await db.refresh(conversation)
    return ConversationResponse.model_validate(conversation)


@router.patch("/{conversation_id}", response_model=ConversationResponse)
async def rename_conversation(
    conversation_id: int,
    data: ConversationRename,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    clean_title = data.title.strip()
    if not clean_title:
        raise HTTPException(status_code=422, detail="عنوان المحادثة لا يمكن أن يكون فارغاً")
    conversation = await get_conversation_or_404(db, conversation_id, current_user.id)
    conversation.title = clean_title[:200]
    conversation.updated_at = utc_now()
    await db.commit()
    await db.refresh(conversation)
    return ConversationResponse.model_validate(conversation)


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    conversation = await get_conversation_or_404(db, conversation_id, current_user.id)
    messages_result = await db.execute(
        select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id)
    )
    messages = messages_result.scalars().all()
    return ConversationDetailResponse(
        **ConversationResponse.model_validate(conversation).model_dump(),
        messages=[MessageResponse.model_validate(m) for m in messages],
    )


@router.post("/{conversation_id}/messages", response_model=MessageResponse, status_code=201)
async def add_message(
    conversation_id: int,
    data: MessageCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    clean_content = data.content.strip()
    if not clean_content:
        raise HTTPException(status_code=422, detail="نص الرسالة لا يمكن أن يكون فارغاً")
    conversation = await get_conversation_or_404(db, conversation_id, current_user.id)
    message = Message(conversation_id=conversation_id, role=data.role, content=clean_content)
    db.add(message)
    if data.role == "user" and conversation.title == "محادثة جديدة":
        conversation.title = clean_content[:50]
    conversation.updated_at = utc_now()
    await db.commit()
    await db.refresh(message)
    return MessageResponse.model_validate(message)


@router.post("/{conversation_id}/ask", response_model=AskResponse)
async def ask_gemini(
    conversation_id: int,
    data: AskRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rate_limiter.check(
        f"chat:ask:{current_user.id}:{client_ip(request)}",
        limit=30,
        window_seconds=60,
    )

    clean_content = data.content.strip()
    if not clean_content:
        raise HTTPException(status_code=422, detail="نص الرسالة لا يمكن أن يكون فارغاً")

    conversation = await get_conversation_or_404(db, conversation_id, current_user.id)
    engine = get_gemini_engine(request)

    user_message = Message(conversation_id=conversation_id, role="user", content=clean_content)
    db.add(user_message)
    if conversation.title == "محادثة جديدة":
        conversation.title = clean_content[:50]
    conversation.updated_at = utc_now()
    await db.commit()
    await db.refresh(user_message)

    history_payload = await build_conversation_context(
        db=db, conversation_id=conversation_id, limit=CONTEXT_WINDOW_LIMIT
    )

    try:
        reply_text = await engine.generate_response(messages=history_payload)
    except Exception:
        await db.rollback()
        logger.exception("فشل توليد رد Gemini للمحادثة %s", conversation_id)
        raise HTTPException(
            status_code=502,
            detail="تعذر إتمام الطلب حالياً. يرجى المحاولة لاحقاً.",
        )

    assistant_message = Message(conversation_id=conversation_id, role="assistant", content=reply_text)
    db.add(assistant_message)
    conversation.updated_at = utc_now()
    await db.commit()
    await db.refresh(assistant_message)

    return AskResponse(
        conversation_id=conversation_id,
        user_message=MessageResponse.model_validate(user_message),
        assistant_message=MessageResponse.model_validate(assistant_message),
    )


@router.post("/{conversation_id}/ask-file", response_model=AskResponse)
async def ask_gemini_with_file(
    conversation_id: int,
    request: Request,
    file: UploadFile = File(...),
    prompt: str = Form(default=""),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rate_limiter.check(
        f"chat:file:{current_user.id}:{client_ip(request)}",
        limit=10,
        window_seconds=60,
    )

    conversation = await get_conversation_or_404(db, conversation_id, current_user.id)
    engine = get_gemini_engine(request)

    safe_name = Path(file.filename or "document").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="نوع الملف غير مدعوم. الأنواع المدعومة: PDF, DOCX, TXT, MD, CSV, JSON, PY, LOG, HTML, XML.",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    _validate_document_bytes(ext, raw_bytes)

    extracted_text = (await extract_text_from_upload(safe_name, raw_bytes)).strip()
    if not extracted_text:
        raise HTTPException(status_code=422, detail="تعذر استخراج نص مقروء من الملف المرفق.")

    truncated = len(extracted_text) > MAX_EXTRACTED_CHARS
    bounded_text = extracted_text[:MAX_EXTRACTED_CHARS]
    clean_prompt = (prompt or "").strip() or "لخّص محتوى هذا الملف وقدّم أبرز النقاط بدقة."
    display_user_content = f"📎 ملف: {safe_name}\nالطلب: {clean_prompt}"

    user_message = Message(conversation_id=conversation_id, role="user", content=display_user_content)
    db.add(user_message)
    if conversation.title == "محادثة جديدة":
        conversation.title = f"ملف: {safe_name}"[:50]
    conversation.updated_at = utc_now()
    await db.commit()
    await db.refresh(user_message)

    history_payload = await build_conversation_context(
        db=db,
        conversation_id=conversation_id,
        limit=CONTEXT_WINDOW_LIMIT,
        exclude_message_id=user_message.id,
    )
    note_suffix = "\n\n[ملاحظة: تم اقتطاع جزء من الملف نظراً لطوله]" if truncated else ""
    model_prompt = (
        f"المستخدم أرفق الملف التالي: {safe_name}\n"
        f"المطلوب منك: {clean_prompt}\n\n"
        f"--- بداية محتوى الملف ---\n{bounded_text}{note_suffix}\n--- نهاية محتوى الملف ---"
    )
    history_payload.append({"role": "user", "content": model_prompt})

    try:
        reply_text = await engine.generate_response(messages=history_payload)
    except Exception:
        await db.rollback()
        logger.exception("فشل تحليل الملف %s للمحادثة %s", safe_name, conversation_id)
        raise HTTPException(
            status_code=502,
            detail="تعذر تحليل الملف حالياً. يرجى المحاولة لاحقاً.",
        )

    assistant_message = Message(conversation_id=conversation_id, role="assistant", content=reply_text)
    db.add(assistant_message)
    conversation.updated_at = utc_now()
    await db.commit()
    await db.refresh(assistant_message)

    return AskResponse(
        conversation_id=conversation_id,
        user_message=MessageResponse.model_validate(user_message),
        assistant_message=MessageResponse.model_validate(assistant_message),
    )


@router.post("/{conversation_id}/design-image", response_model=AskResponse)
async def design_or_edit_image(
    conversation_id: int,
    request: Request,
    prompt: str = Form(default=""),
    image: Optional[UploadFile] = File(default=None),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """إنشاء صورة جديدة عبر Cloudflare، مع تحويل الصورة المرفوعة إلى وصف تلقائي كمرجع."""
    rate_limiter.check(
        f"chat:image:{current_user.id}:{client_ip(request)}",
        limit=6,
        window_seconds=60,
    )

    clean_prompt = (prompt or "").strip()

    ref_bytes: Optional[bytes] = None
    ref_mime = "image/jpeg"
    ref_url: Optional[str] = None

    if image is not None and image.filename:
        safe_name = Path(image.filename).name
        ext = Path(safe_name).suffix.lower()
        ref_bytes = await image.read(MAX_IMAGE_UPLOAD_BYTES + 1)
        ref_mime = _validate_image_bytes(ext, ref_bytes)
        ref_url = await asyncio.to_thread(
            _save_image_bytes, ref_bytes, ref_mime, "ref", current_user.id
        )

    if not clean_prompt and ref_bytes is None:
        raise HTTPException(status_code=422, detail="يرجى كتابة وصف الصورة أو إرفاق صورة مرجعية.")

    conversation = await get_conversation_or_404(db, conversation_id, current_user.id)
    engine = get_gemini_engine(request)

    display_prompt = clean_prompt or "أعد إنشاء هذه الصورة بدقة"
    user_content = f"🎨 طلب تصميم صورة: {display_prompt}"
    if ref_url:
        user_content += f"\n[IMAGE:{ref_url}]"

    user_message = Message(conversation_id=conversation_id, role="user", content=user_content)
    db.add(user_message)
    if conversation.title == "محادثة جديدة":
        conversation.title = f"تصميم: {display_prompt}"[:50]
    conversation.updated_at = utc_now()
    await db.commit()
    await db.refresh(user_message)

    try:
        effective_prompt = clean_prompt
        note_prefix = ""
        if ref_bytes is not None:
            image_desc = await engine.describe_image_for_generation(
                image_bytes=ref_bytes,
                mime_type=ref_mime,
                user_prompt=clean_prompt,
            )
            effective_prompt = image_desc
            note_prefix = "(إعادة إنشاء مستوحاة من الصورة المرفوعة — ليس تعديلاً مباشراً للبكسل) "

        out_bytes, out_mime, caption = await engine.generate_or_edit_image(
            prompt=effective_prompt,
            reference_image_bytes=None,
            reference_mime_type="image/jpeg",
        )
    except Exception as error:
        await db.rollback()
        logger.exception("فشل تصميم الصورة للمحادثة %s", conversation_id)
        error_text = str(error).lower()
        status_code = getattr(error, "status_code", None) or getattr(error, "code", None)
        if status_code == 429 or "429" in error_text or "resource_exhausted" in error_text:
            raise HTTPException(
                status_code=429,
                detail="حصة إنشاء الصور غير متاحة حالياً. يرجى المحاولة لاحقاً.",
            )
        raise HTTPException(
            status_code=502,
            detail="تعذر تصميم الصورة حالياً. يرجى المحاولة لاحقاً.",
        )

    generated_url = await asyncio.to_thread(
        _save_image_bytes, out_bytes, out_mime, "luxury", current_user.id
    )
    assistant_content = f"{note_prefix}{caption}\n[IMAGE:{generated_url}]"

    assistant_message = Message(
        conversation_id=conversation_id,
        role="assistant",
        content=assistant_content,
    )
    db.add(assistant_message)
    conversation.updated_at = utc_now()
    await db.commit()
    await db.refresh(assistant_message)

    return AskResponse(
        conversation_id=conversation_id,
        user_message=MessageResponse.model_validate(user_message),
        assistant_message=MessageResponse.model_validate(assistant_message),
    )


@router.delete("/{conversation_id}")
async def delete_conversation(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    conversation = await get_conversation_or_404(db, conversation_id, current_user.id)
    messages_result = await db.execute(
        select(Message).where(Message.conversation_id == conversation_id)
    )
    messages = list(messages_result.scalars().all())

    await db.delete(conversation)
    await db.commit()

    await asyncio.to_thread(_delete_conversation_media_files, messages, current_user.id)
    return {"status": "success", "message": "تم حذف المحادثة بنجاح"}