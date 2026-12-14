
import json
import copy
import hashlib
import argparse

from typing import Any

from storage import connect_database
from image_registry import initialize_image_registry


def enrich_article(
    article: dict[str, Any],
    descriptions: dict[str, dict[str, Any]]
) -> dict[str, Any]:

    # Preserve the original article.
    enriched = copy.deepcopy(article)

    visual_count = 0

    def enrich_image(image: dict[str, Any]) -> bool:

        image_url = image.get("url", "")

        visual = descriptions.get(image_url)

        # Remove any stale visual interpretation.
        image["description"] = None

        image.pop("visual_provenance", None)

        if visual is None:
            return False

        description = (
            "[AI-generated screenshot interpretation; "
            "not independently verified]\n"
            + visual["description"]
        )

        image["description"] = description

        image["visual_provenance"] = {
            "image_hash": visual["image_hash"],
            "vision_model": visual["vision_model"],
            "prompt_version": visual["prompt_version"],
            "source_url": image_url
        }

        return True

    # Enrich screenshots in their original positions.
    for block in enriched["content"]:

        if block.get("type") == "image":

            if enrich_image(block):

                visual_count += 1

    # Keep the article's image metadata consistent.
    for image in enriched.get("images", []):

        enrich_image(image)

    enriched["visual_count"] = visual_count

    # Generate a fingerprint for the enriched
    # representation, not the original article.
    payload = {
        key: value

        for key, value in enriched.items()

        if key != "content_hash"
    }

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True
    )

    enriched["content_hash"] = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    return enriched


def load_visual_descriptions(
    connection,
    article_id: str
) -> dict[str, dict[str, Any]]:

    rows = connection.execute("""
        SELECT DISTINCT

            v.image_url,

            v.description,

            v.image_hash,

            v.vision_model,

            v.prompt_version

        FROM visual_assets v

        JOIN article_images a

            ON a.image_url = v.image_url

        WHERE a.article_id = ?

          AND v.status IN ('described', 'enriched')

          AND v.description IS NOT NULL

          AND LENGTH(TRIM(v.description)) > 0

          AND v.image_hash IS NOT NULL

    """, (
        article_id,
    )).fetchall()

    return {
        row["image_url"]: dict(row)
        for row in rows
    }


def get_enriched_article(
    article_id: str
) -> dict[str, Any]:

    connection = connect_database()

    try:

        initialize_image_registry(connection)

        row = connection.execute("""
            SELECT content_json

            FROM articles

            WHERE article_id = ?

              AND status = 'ready'

        """, (
            article_id,
        )).fetchone()

        if row is None:

            raise ValueError(
                f"Article {article_id} was not found."
            )

        article = json.loads(
            row["content_json"]
        )

        descriptions = load_visual_descriptions(
            connection,
            article_id
        )

        return enrich_article(
            article,
            descriptions
        )

    finally:

        connection.close()


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Article Visual Enrichment"
    )

    parser.add_argument(
        "--article-id",
        required=True
    )

    args = parser.parse_args()

    article = get_enriched_article(
        args.article_id
    )

    print("\n--- VISUAL ENRICHMENT ---")

    print("Title:", article["title"])

    print("Source:", article["url"])

    print(
        "Total images:",
        len(article.get("images", []))
    )

    print(
        "Enriched images:",
        article["visual_count"]
    )

    print(
        "Enriched content hash:",
        article["content_hash"]
    )

    section = "Introduction"

    for block in article["content"]:

        if block.get("type") == "heading":

            section = block["text"]

        elif block.get("type") == "image":

            print("\n" + "=" * 60)

            print("Section:", section)

            print("Image ID:", block["image_id"])

            print("URL:", block["url"])

            print(
                "Description:",
                block.get("description")
                or "Not yet available"
            )

            if block.get("visual_provenance"):

                print(
                    "Provenance:",
                    block["visual_provenance"]
                )


if __name__ == "__main__":

    main()
