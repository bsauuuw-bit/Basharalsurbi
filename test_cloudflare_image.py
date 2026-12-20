
import asyncio
from pathlib import Path

from app.core.gemini_engine import GeminiEngine


async def main():
    engine = GeminiEngine()

    try:
        prompt = (
            "A realistic photograph of a traditional Yemeni "
            "stone house on a mountain, warm natural sunlight, "
            "clear blue sky, wide angle view."
        )

        print("Sending image generation request...")

        image_bytes, mime_type, message = (
            await engine.generate_or_edit_image(prompt)
        )

        extension = "jpg" if "jpeg" in mime_type else "png"

        output_path = Path("test_cloudflare_result").with_suffix(
            f".{extension}"
        )

        output_path.write_bytes(image_bytes)

        print("SUCCESS:", message)
        print("MIME:", mime_type)
        print("Image size:", len(image_bytes), "bytes")
        print("Saved to:", output_path.resolve())

    except Exception as error:
        print("IMAGE GENERATION FAILED:")
        print(type(error).__name__, str(error))

    finally:
        await engine.close()


if __name__ == "__main__":
    asyncio.run(main())
