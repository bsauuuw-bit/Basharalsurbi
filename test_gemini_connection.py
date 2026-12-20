
import asyncio

from google import genai
from app.core.config import AIConfig


async def main():
    AIConfig.validate()

    client = genai.Client(
        api_key=AIConfig.GEMINI_API_KEY
    )

    try:
        response = await client.aio.models.generate_content(
            model=AIConfig.GEMINI_MODEL,
            contents="أجب بالعربية: هل اتصال BASHAR AI يعمل؟"
        )

        print("\nنتيجة اختبار Gemini:")
        print(response.text)

    except Exception as error:
        print("\nفشل الاتصال:")
        print(type(error).__name__, str(error))

    finally:
        await client.aio.aclose()


if __name__ == "__main__":
    asyncio.run(main())
