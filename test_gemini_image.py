import asyncio
from pathlib import Path

from app.core.gemini_engine import GeminiEngine


async def main():
    engine = None

    try:
        print("Connecting to Gemini Image Model...")

        engine = GeminiEngine()

        print("Generating test image...")

        image_bytes, mime_type, caption = (
            await engine.generate_or_edit_image(
                prompt=(
                    "Create a beautiful professional image of "
                    "a modern futuristic AI assistant workspace, "
                    "with elegant blue lighting and realistic details."
                )
            )
        )

        extension = "png" if mime_type == "image/png" else "jpg"
        output_path = Path("test_gemini_image." + extension)

        output_path.write_bytes(image_bytes)

        print("\n" + "=" * 50)
        print("IMAGE GENERATION SUCCESS")
        print("=" * 50)
        print("Image model:", engine.image_model)
        print("MIME type:", mime_type)
        print("Image size:", len(image_bytes), "bytes")
        print("Saved to:", output_path.resolve())
        print("Caption:", caption)
        print("=" * 50)

    except Exception as error:
        print("\nIMAGE GENERATION FAILED")
        print(f"Error: {type(error).__name__}: {error}")

    finally:
        if engine is not None:
            await engine.close()


if __name__ == "__main__":
    asyncio.run(main())
