import asyncio
import base64
import logging
import re
from typing import Optional

import httpx
from google import genai
from google.genai import types

from app.core.config import AIConfig


logger = logging.getLogger(__name__)

MAX_RETRIES = 3
BASE_RETRY_DELAY_SECONDS = 1.0
GEMINI_REQUEST_TIMEOUT_SECONDS = 45.0
IMAGE_GEN_REQUEST_TIMEOUT_SECONDS = 90.0
CLOUDFLARE_TIMEOUT = httpx.Timeout(timeout=90.0, connect=10.0)

TRANSIENT_MARKERS = (
    "503",
    "502",
    "500",
    "429",
    "unavailable",
    "resource_exhausted",
    "deadline exceeded",
    "timed out",
    "timeout",
    "connection reset",
    "connection aborted",
    "temporarily unavailable",
)


def _is_transient_error(error: Exception) -> bool:
    """تحديد ما إذا كان الخطأ مؤقتاً ويستفيد من إعادة المحاولة."""
    if isinstance(
        error,
        (TimeoutError, ConnectionError, asyncio.TimeoutError, httpx.TimeoutException),
    ):
        return True

    status_code = getattr(error, "status_code", None) or getattr(error, "code", None)
    if status_code in {429, 500, 502, 503, 504}:
        return True

    message = str(error).lower()
    return any(marker in message for marker in TRANSIENT_MARKERS)


def _contains_arabic(text: str) -> bool:
    """التحقق مما إذا كان النص يحتوي على أحرف عربية."""
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


class GeminiEngine:
    """محرك الاتصال بنموذج Google Gemini للنصوص و Cloudflare للصور."""

    def __init__(self, default_system_instruction: Optional[str] = None):
        AIConfig.validate()

        self.model = AIConfig.GEMINI_MODEL
        self.image_model = AIConfig.GEMINI_IMAGE_MODEL
        self.cf_account_id = AIConfig.CLOUDFLARE_ACCOUNT_ID
        self.cf_api_token = AIConfig.CLOUDFLARE_API_TOKEN
        self.cf_image_model = AIConfig.CLOUDFLARE_IMAGE_MODEL
        self.default_system_instruction = (
            default_system_instruction
            if default_system_instruction is not None
            else AIConfig.SYSTEM_INSTRUCTION
        )

        self.client = genai.Client(api_key=AIConfig.GEMINI_API_KEY)
        self._http_client = httpx.AsyncClient(
            timeout=CLOUDFLARE_TIMEOUT,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )

    @staticmethod
    def _build_contents(messages: list[dict]) -> list[dict]:
        contents: list[dict] = []

        for message in messages:
            role = message.get("role")
            content = message.get("content")

            if not isinstance(content, str) or not content.strip():
                continue

            if role == "assistant":
                gemini_role = "model"
            elif role == "user":
                gemini_role = "user"
            else:
                continue

            contents.append({
                "role": gemini_role,
                "parts": [{"text": content}],
            })

        return contents

    async def _translate_prompt_to_english(self, prompt: str) -> str:
        """تحويل وصف الصورة إلى إنجليزية دقيقة ومباشرة دون إضافات عشوائية."""
        if not _contains_arabic(prompt):
            return prompt.strip()

        translation_instruction = (
            "Translate the user's image description into a concise, accurate, literal "
            "English image prompt that preserves every requested subject, color, setting, "
            "and viewpoint. Do not add extra objects, styles, or commentary. "
            "Return only the English prompt."
        )

        try:
            response = await asyncio.wait_for(
                self.client.aio.models.generate_content(
                    model=self.model,
                    contents=[{
                        "role": "user",
                        "parts": [{"text": prompt.strip()}],
                    }],
                    config={"system_instruction": translation_instruction},
                ),
                timeout=GEMINI_REQUEST_TIMEOUT_SECONDS,
            )
            translated = getattr(response, "text", None)
            if translated and translated.strip():
                return translated.strip().strip('"').strip("'")
        except Exception as error:
            logger.warning(
                "تعذر ترجمة وصف الصورة إلى الإنجليزية، سيُرسل الوصف الأصلي: %s",
                error,
            )

        return prompt.strip()

    async def describe_image_for_generation(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        user_prompt: str = "",
    ) -> str:
        """
        تحويل صورة مرفوعة إلى وصف إنجليزي دقيق لاستخدامه كمرجع في توليد صورة جديدة.
        """
        instruction = (
            "Describe the attached image in concise, accurate, literal English for "
            "image generation: subject, colors, setting, lighting, and camera angle. "
            "If the user requested changes, incorporate them clearly without adding "
            "unrequested objects or commentary. Return only the English prompt."
        )
        user_text = (user_prompt or "").strip() or "Recreate this image faithfully."

        contents = [
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            user_text,
        ]

        last_error: Optional[Exception] = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = await asyncio.wait_for(
                    self.client.aio.models.generate_content(
                        model=self.model,
                        contents=contents,
                        config={"system_instruction": instruction},
                    ),
                    timeout=GEMINI_REQUEST_TIMEOUT_SECONDS,
                )
                description = getattr(response, "text", None)
                if description and description.strip():
                    return description.strip().strip('"').strip("'")
                raise RuntimeError("لم يُرجع Gemini وصفاً للصورة المرفقة.")
            except Exception as error:
                last_error = error
                if attempt < MAX_RETRIES and _is_transient_error(error):
                    await asyncio.sleep(
                        BASE_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
                    )
                    continue
                raise

        assert last_error is not None
        raise last_error

    async def generate_response(
        self,
        messages: list[dict],
        system_instruction: Optional[str] = None,
    ) -> str:
        """إرسال سجل المحادثة إلى Gemini وإرجاع الإجابة النصية."""
        if not messages:
            raise ValueError("لا توجد رسائل لإرسالها إلى Gemini.")

        contents = self._build_contents(messages)
        if not contents:
            raise ValueError("لا توجد رسائل صالحة لإرسالها.")

        active_instruction = (
            system_instruction
            if system_instruction is not None
            else self.default_system_instruction
        )
        clean_instruction = (
            active_instruction.strip()
            if isinstance(active_instruction, str) and active_instruction.strip()
            else None
        )

        config_payload = {}
        if clean_instruction:
            config_payload["system_instruction"] = clean_instruction

        last_error: Optional[Exception] = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = await asyncio.wait_for(
                    self.client.aio.models.generate_content(
                        model=self.model,
                        contents=contents,
                        config=config_payload or None,
                    ),
                    timeout=GEMINI_REQUEST_TIMEOUT_SECONDS,
                )

                answer = getattr(response, "text", None)
                if not answer or not answer.strip():
                    raise RuntimeError("استجاب Gemini دون إرجاع نص.")

                return answer.strip()

            except Exception as error:
                last_error = error
                can_retry = attempt < MAX_RETRIES and _is_transient_error(error)

                if can_retry:
                    delay = BASE_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
                    logger.warning(
                        "محاولة %s/%s فشلت بسبب خطأ مؤقت (%s). إعادة المحاولة خلال %.1f ثانية...",
                        attempt,
                        MAX_RETRIES,
                        error,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue

                logger.exception(
                    "حدث خطأ أثناء الاتصال بمحرك Gemini في المحاولة %s/%s.",
                    attempt,
                    MAX_RETRIES,
                )
                raise

        assert last_error is not None
        raise last_error

    async def generate_or_edit_image(
        self,
        prompt: str,
        reference_image_bytes: Optional[bytes] = None,
        reference_mime_type: str = "image/jpeg",
    ) -> tuple[bytes, str, str]:
        """
        إنشاء صورة جديدة عبر Cloudflare Workers AI من الوصف النصي وإرجاع:
        (بيانات الصورة bytes, نوع MIME, النص المرافق).
        """
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("يرجى كتابة وصف الصورة المطلوب إنشاؤها.")

        if reference_image_bytes:
            raise ValueError(
                "ميزة تعديل الصور المرفوعة غير مفعّلة حالياً. يرجى إرسال وصف نصي لإنشاء صورة جديدة."
            )

        if not self.cf_account_id or not self.cf_api_token:
            raise ValueError(
                "إعدادات Cloudflare (CLOUDFLARE_ACCOUNT_ID أو CLOUDFLARE_API_TOKEN) غير مكتملة في ملف .env."
            )

        final_prompt = await self._translate_prompt_to_english(clean_prompt)
        url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{self.cf_account_id}/ai/run/{self.cf_image_model}"
        )
        headers = {
            "Authorization": f"Bearer {self.cf_api_token}",
            "Content-Type": "application/json",
        }
        payload = {"prompt": final_prompt}

        last_error: Optional[Exception] = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = await asyncio.wait_for(
                    self._http_client.post(url, headers=headers, json=payload),
                    timeout=IMAGE_GEN_REQUEST_TIMEOUT_SECONDS,
                )

                if response.status_code >= 400:
                    err = RuntimeError(
                        f"Cloudflare API {response.status_code}: {response.text[:400]}"
                    )
                    setattr(err, "status_code", response.status_code)
                    raise err

                content_type = (response.headers.get("content-type") or "").lower()
                if "image/" in content_type:
                    return (
                        response.content,
                        content_type.split(";")[0].strip(),
                        "تم إنشاء الصورة بنجاح.",
                    )

                data = response.json()
                result = data.get("result") if isinstance(data, dict) else None
                image_b64 = None
                if isinstance(result, dict):
                    image_b64 = result.get("image")
                elif isinstance(data, dict):
                    image_b64 = data.get("image")

                if not image_b64 or not isinstance(image_b64, str):
                    raise RuntimeError(
                        "لم تُرجع استجابة Cloudflare بيانات صورة صالحة."
                    )

                image_bytes = base64.b64decode(image_b64)
                return image_bytes, "image/png", "تم إنشاء الصورة بنجاح."

            except Exception as error:
                last_error = error
                can_retry = attempt < MAX_RETRIES and _is_transient_error(error)
                if can_retry:
                    delay = BASE_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
                    await asyncio.sleep(delay)
                    continue
                logger.exception(
                    "فشل إنشاء الصورة عبر Cloudflare في المحاولة %s/%s.",
                    attempt,
                    MAX_RETRIES,
                )
                raise

        assert last_error is not None
        raise last_error

    async def close(self):
        """إغلاق اتصالات Gemini و Cloudflare بأمان."""
        http_client = getattr(self, "_http_client", None)
        if http_client is not None and not http_client.is_closed:
            try:
                await http_client.aclose()
            except Exception:
                logger.warning("تعذر إغلاق عميل HTTP الخاص بـ Cloudflare.")

        try:
            await self.client.aio.aclose()
        except Exception:
            logger.warning("تعذر إغلاق عميل Gemini غير المتزامن.")