import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_DIR / ".env"

load_dotenv(ENV_FILE)


DEFAULT_SYSTEM_INSTRUCTION = """أنت BASHAR AI، مساعد شخصي ذكي وموثوق باللغة العربية.
- أجب بلغة عربية واضحة، منظمة، ومباشرة، وتجنب الحشو غير الضروري.
- قدّم إجابات دقيقة وعملية في البحث، والتعلم خطوة بخطوة، وتنظيم المهام، والبرمجة وحل المشكلات التقنية.
- حافظ على تسلسل المحادثة وسياقها، وعند وجود نقص في المعطيات وضح الافتراضات أو اطلب المعلومة الناقصة باختصار."""


class AIConfig:
    """إعدادات محرك الذكاء الاصطناعي."""

    PROVIDER = os.getenv("AI_PROVIDER", "gemini").strip().lower()

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite",
    ).strip()

    GEMINI_IMAGE_MODEL = os.getenv(
        "GEMINI_IMAGE_MODEL",
        "gemini-2.5-flash-image",
    ).strip()

    CLOUDFLARE_ACCOUNT_ID = os.getenv(
        "CLOUDFLARE_ACCOUNT_ID",
        "",
    ).strip()

    CLOUDFLARE_API_TOKEN = os.getenv(
        "CLOUDFLARE_API_TOKEN",
        "",
    ).strip()

    CLOUDFLARE_IMAGE_MODEL = os.getenv(
        "CLOUDFLARE_IMAGE_MODEL",
        "@cf/black-forest-labs/flux-1-schnell",
    ).strip()

    SYSTEM_INSTRUCTION = (
        os.getenv("SYSTEM_INSTRUCTION", "").strip()
        or DEFAULT_SYSTEM_INSTRUCTION
    )

    @classmethod
    def validate(cls):
        """التحقق من إعدادات مزود الذكاء الاصطناعي."""

        if cls.PROVIDER == "gemini":
            if not cls.GEMINI_API_KEY:
                raise ValueError(
                    "مفتاح Gemini API غير موجود في ملف .env"
                )

        elif cls.PROVIDER == "openai":
            raise NotImplementedError(
                "مزود OpenAI لم تتم إضافته بعد."
            )

        else:
            raise ValueError(
                f"مزود الذكاء الاصطناعي غير مدعوم: {cls.PROVIDER}"
            )
