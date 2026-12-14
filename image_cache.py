
import io
import json
import hashlib
import argparse
import tempfile

from pathlib import Path
from typing import Any

from PIL import Image

from storage import connect_database

from image_registry import (
    initialize_image_registry,
    current_time,
    print_statistics
)


CACHE_DIR = Path("data/image_cache")

MAX_IMAGE_BYTES = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 25_000_000


SUPPORTED_FORMATS = {
    "PNG": ("png", "image/png"),
    "JPEG": ("jpg", "image/jpeg"),
    "WEBP": ("webp", "image/webp")
}


def read_image(file_path: Path) -> bytes:

    if not file_path.is_file():
        raise ValueError(
            f"Image file does not exist: {file_path}"
        )

    with file_path.open("rb") as file:

        data = file.read(MAX_IMAGE_BYTES + 1)

    if not data:
        raise ValueError(
            "Image file is empty."
        )

    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(
            "Image exceeds maximum file size."
        )

    return data


def validate_image(
    data: bytes
) -> dict[str, Any]:

    if not data:
        raise ValueError(
            "Image data is empty."
        )

    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(
            "Image exceeds maximum file size."
        )

    # Inspect the actual image rather than
    # trusting its filename extension.
    with Image.open(io.BytesIO(data)) as image:

        image_format = image.format

        if (
            image_format is None
            or image_format not in SUPPORTED_FORMATS
        ):
            raise ValueError(
                f"Unsupported image format: {image_format}"
            )

        width, height = image.size

        if width < 1 or height < 1:
            raise ValueError(
                "Invalid image dimensions."
            )

        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError(
                "Image exceeds maximum pixel count."
            )

        if getattr(image, "is_animated", False):
            raise ValueError(
                "Animated images are not supported."
            )

        # Verify image file integrity.
        image.verify()

    # Reopen and decode the image to detect
    # additional corruption or decoding errors.
    with Image.open(io.BytesIO(data)) as image:

        image.load()

    extension, mime_type = SUPPORTED_FORMATS[
        image_format
    ]

    return {
        "format": image_format,
        "extension": extension,
        "mime_type": mime_type,
        "width": width,
        "height": height,
        "size_bytes": len(data)
    }


def calculate_image_hash(
    data: bytes
) -> str:

    return hashlib.sha256(data).hexdigest()


def cache_image(
    data: bytes
) -> dict[str, Any]:

    metadata = validate_image(data)

    image_hash = calculate_image_hash(data)

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    extension = metadata["extension"]

    cache_path = CACHE_DIR / (
        f"{image_hash}.{extension}"
    )

    reused = False

    # Check whether identical content
    # has already been cached.
    if cache_path.is_file():

        existing_data = read_image(cache_path)

        existing_hash = calculate_image_hash(
            existing_data
        )

        if existing_hash != image_hash:

            raise ValueError(
                "Existing cached image is corrupted."
            )

        reused = True

    else:

        # Write to a temporary file first.
        # This prevents incomplete cache files
        # if the program is interrupted.
        temporary_path: Path | None = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=CACHE_DIR,
                suffix=".tmp",
                delete=False
            ) as temporary_file:

                temporary_path = Path(
                    temporary_file.name
                )

                temporary_file.write(data)

            temporary_path.replace(cache_path)

        finally:

            if (
                temporary_path is not None
                and temporary_path.exists()
            ):

                temporary_path.unlink()

    return {
        **metadata,
        "image_hash": image_hash,
        "local_path": cache_path.as_posix(),
        "cache_reused": reused
    }


def register_local_image(
    image_url: str,
    file_path: Path
) -> dict[str, Any]:

    connection = connect_database()

    try:

        initialize_image_registry(connection)

        row = connection.execute("""
            SELECT *

            FROM visual_assets

            WHERE image_url = ?

              AND EXISTS (

                  SELECT 1

                  FROM article_images

                  WHERE article_images.image_url =
                        visual_assets.image_url
              )
        """, (
            image_url,
        )).fetchone()

        if row is None:
            raise ValueError(
                "Image URL is not registered "
                "in an active article."
            )

        # Validate and cache the acquired file.
        data = read_image(file_path)

        cached = cache_image(data)

        previous_hash = row["image_hash"]

        current_hash = cached["image_hash"]

        content_changed = (
            previous_hash is not None
            and previous_hash != current_hash
        )

        # Preserve existing descriptions only
        # when the image content remains identical.
        preserve_description = (
            previous_hash == current_hash
            and bool(row["description"])
            and row["status"] in (
                "described",
                "enriched"
            )
        )

        if preserve_description:

            status = row["status"]

            description = row["description"]

            vision_model = row["vision_model"]

            prompt_version = row["prompt_version"]

        else:

            status = "downloaded"

            description = None

            vision_model = None

            prompt_version = None

        with connection:

            connection.execute("""
                UPDATE visual_assets

                SET image_hash = ?,

                    local_path = ?,

                    mime_type = ?,

                    size_bytes = ?,

                    status = ?,

                    description = ?,

                    vision_model = ?,

                    prompt_version = ?,

                    error = NULL,

                    updated_at = ?

                WHERE image_url = ?
            """, (
                current_hash,
                cached["local_path"],
                cached["mime_type"],
                cached["size_bytes"],
                status,
                description,
                vision_model,
                prompt_version,
                current_time(),
                image_url
            ))

        return {
            **cached,
            "image_url": image_url,
            "status": status,
            "content_changed": content_changed,
            "description_preserved":
                preserve_description
        }

    finally:

        connection.close()


def register_sample_image() -> dict[str, Any]:

    article_path = Path(
        "data/sample_article.json"
    )

    image_path = Path(
        "data/sample_image.png"
    )

    if not article_path.is_file():

        raise ValueError(
            "Sample article JSON is missing."
        )

    with article_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        article = json.load(file)

    images = article.get("images", [])

    if not images:

        raise ValueError(
            "Sample article contains no images."
        )

    # Our previous experiment downloaded
    # the first screenshot from this article.
    image_url = images[0]["url"]

    # Verify that this is the same screenshot
    # used during our earlier vision experiment.
    expected_hash = (
        "9b71fcc053681b5676beb421dd79e8eef"
        "1a8b90ea7db368993f532bd6f8197f9"
    )

    actual_hash = calculate_image_hash(
        read_image(image_path)
    )

    if actual_hash != expected_hash:

        raise ValueError(
            "Sample image does not match the "
            "previously recorded fingerprint."
        )

    return register_local_image(
        image_url=image_url,
        file_path=image_path
    )


def inspect_cached_images() -> None:

    connection = connect_database()

    try:

        initialize_image_registry(connection)

        rows = connection.execute("""
            SELECT DISTINCT

                image_hash,

                local_path,

                size_bytes

            FROM visual_assets

            WHERE image_hash IS NOT NULL

              AND local_path IS NOT NULL

        """).fetchall()

        valid = 0

        invalid = 0

        total_bytes = 0

        for row in rows:

            try:

                path = Path(row["local_path"])

                data = read_image(path)

                validate_image(data)

                image_hash = calculate_image_hash(
                    data
                )

                if image_hash != row["image_hash"]:

                    raise ValueError(
                        "Image hash mismatch."
                    )

                if len(data) != row["size_bytes"]:

                    raise ValueError(
                        "Image size mismatch."
                    )

                valid += 1

                total_bytes += len(data)

            except (
                OSError,
                ValueError,
                SyntaxError,
                Image.DecompressionBombError
            ) as error:

                invalid += 1

                print(
                    "Invalid cache:",
                    row["local_path"],
                    error
                )

        print("\n--- IMAGE CACHE AUDIT ---")

        print("Valid cached images:", valid)

        print("Invalid cached images:", invalid)

        print(
            f"Total validated cache size: "
            f"{total_bytes / 1024:.2f} KiB"
        )

    finally:

        connection.close()


def print_result(
    result: dict[str, Any]
) -> None:

    print("\n--- IMAGE CACHE RESULT ---")

    print("Image URL:", result["image_url"])

    print("Format:", result["format"])

    print(
        "Dimensions:",
        f"{result['width']} x {result['height']}"
    )

    print(
        "File size:",
        result["size_bytes"],
        "bytes"
    )

    print("SHA-256:", result["image_hash"])

    print("Cache path:", result["local_path"])

    print(
        "Cache reused:",
        result["cache_reused"]
    )

    print(
        "Content changed:",
        result["content_changed"]
    )

    print(
        "Description preserved:",
        result["description_preserved"]
    )

    print("Status:", result["status"])


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Knowledge Brain Image Cache"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    commands.add_parser("sample")

    register = commands.add_parser("register")

    register.add_argument(
        "--url",
        required=True
    )

    register.add_argument(
        "--file",
        required=True
    )

    commands.add_parser("audit")

    commands.add_parser("stats")

    args = parser.parse_args()

    try:

        if args.command == "sample":

            result = register_sample_image()

            print_result(result)

        elif args.command == "register":

            result = register_local_image(
                image_url=args.url,
                file_path=Path(args.file)
            )

            print_result(result)

        elif args.command == "audit":

            inspect_cached_images()

        elif args.command == "stats":

            print_statistics()

    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError
    ) as error:

        print("Image processing error:", error)


if __name__ == "__main__":

    main()
