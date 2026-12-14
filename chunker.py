
import json
from pathlib import Path
from typing import Any

from storage import get_article_id


MAX_CHARS = 1000


def split_long_text(
    text: str,
    max_chars: int
) -> list[str]:

    words = text.split()
    parts = []
    buffer = []

    current_length = 0

    for word in words:

        if buffer and current_length + len(word) + 1 > max_chars:

            parts.append(" ".join(buffer))

            buffer = []
            current_length = 0

        buffer.append(word)
        current_length += len(word) + 1

    if buffer:
        parts.append(" ".join(buffer))

    return parts


def create_chunks(
    article: dict[str, Any]
) -> list[dict[str, Any]]:

    article_id = get_article_id(article["url"])

    category = article.get("category") or {}
    folder = article.get("folder") or {}

    chunks = []

    section = "Introduction"

    text_buffer = []
    image_buffer = []

    def flush_chunk() -> None:

        text = "\n".join(text_buffer).strip()

        if not text and not image_buffer:
            return

        chunk = {
            "chunk_id": f"{article_id}_{len(chunks) + 1}",
            "article_id": article_id,
            "title": article["title"],
            "category": category.get("name", ""),
            "folder": folder.get("name", ""),
            "section": section,
            "text": text,
            "images": list(image_buffer),
            "url": article["url"],
            "content_hash": article["content_hash"]
        }

        chunks.append(chunk)

        text_buffer.clear()
        image_buffer.clear()

    def add_text(text: str) -> None:

        text = text.strip()

        if not text:
            return

        for part in split_long_text(text, MAX_CHARS):

            current_length = len(
                "\n".join(text_buffer)
            )

            if (
                text_buffer
                and current_length + len(part) + 1 > MAX_CHARS
            ):
                flush_chunk()

            text_buffer.append(part)

    for block in article["content"]:

        block_type = block["type"]

        if block_type == "heading":

            heading = block["text"]

            # Skip duplicate article title
            if heading == article["title"]:
                continue

            flush_chunk()

            section = heading

        elif block_type == "text":

            add_text(block["text"])

        elif block_type == "image":

            image_buffer.append({
                "image_id": block["image_id"],
                "url": block["url"],
                "description": block.get("description")
            })

            if block.get("description"):

                add_text(
                    "Screenshot: "
                    + block["description"]
                )

        elif block_type == "table":

            # Repeat the first row to retain column context.
            rows = block["rows"]

            if not rows:
                continue

            header = " | ".join(rows[0])

            if len(rows) == 1:
                add_text(header)

            else:
                for row in rows[1:]:
                    add_text(
                        header + "\n" + " | ".join(row)
                    )

    flush_chunk()

    return chunks


def main() -> None:

    article = json.loads(
        Path("data/sample_article.json").read_text(
            encoding="utf-8"
        )
    )

    chunks = create_chunks(article)

    print("\n--- KNOWLEDGE CHUNKING ---")
    print("Article:", article["title"])
    print("Total chunks:", len(chunks))

    for chunk in chunks:

        print("\n" + "=" * 50)

        print("Chunk ID:", chunk["chunk_id"])
        print("Section:", chunk["section"])
        print("Category:", chunk["category"])
        print("Characters:", len(chunk["text"]))
        print("Images:", len(chunk["images"]))

        print("\nContent:")
        print(chunk["text"])

    output = Path("data/sample_chunks.json")

    output.write_text(
        json.dumps(
            chunks,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nChunks saved to:", output)


if __name__ == "__main__":
    main()
