
import asyncio

from app.core.gemini_engine import GeminiEngine


async def main():
    engine = None

    try:
        print("Connecting to Gemini...")

        engine = GeminiEngine()

        print("Sending test message...")

        answer = await engine.generate_response(
            messages=[
                {
                    "role": "user",
                    "content": "مرحباً، أنا أختبر محرك BASHAR AI. عرّف بنفسك باختصار باللغة العربية."
                }
            ]
        )

        print("\n" + "=" * 50)
        print("GEMINI RESPONSE:")
        print("=" * 50)
        print(answer)
        print("=" * 50)

        print("\nSUCCESS: Gemini connection is working.")

    except Exception as error:
        print("\nGEMINI CONNECTION FAILED")
        print(f"Error: {type(error).__name__}: {error}")

    finally:
        if engine is not None:
            await engine.close()


if __name__ == "__main__":
    asyncio.run(main())
