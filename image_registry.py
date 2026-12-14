
import json
import argparse
import sqlite3

from datetime import datetime, timezone
from typing import Any

from storage import connect_database


def current_time() -> str:

    return datetime.now(timezone.utc).isoformat()


def initialize_image_registry(
    connection: sqlite3.Connection
) -> None:

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    with connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS visual_assets (

                image_url TEXT PRIMARY KEY,

                image_hash TEXT,

                local_path TEXT,

                mime_type TEXT,

                size_bytes INTEGER,

                description TEXT,

                vision_model TEXT,

                prompt_version TEXT,

                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (
                        status IN (
                            'pending',
                            'downloaded',
                            'described',
                            'enriched',
                            'failed',
                            'blocked'
                        )
                    ),

                attempts INTEGER NOT NULL DEFAULT 0,

                error TEXT,

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS article_images (

                article_id TEXT NOT NULL,

                image_id TEXT NOT NULL,

                image_url TEXT NOT NULL,

                section TEXT NOT NULL,

                alt_text TEXT,

                PRIMARY KEY (
                    article_id,
                    image_id
                ),

                FOREIGN KEY(article_id)
                    REFERENCES articles(article_id)
                    ON DELETE CASCADE,

                FOREIGN KEY(image_url)
                    REFERENCES visual_assets(image_url)
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_visual_asset_status

            ON visual_assets(status)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_visual_asset_hash

            ON visual_assets(image_hash)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_article_image_url

            ON article_images(image_url)
        """)


def extract_image_references(
    article_id: str,
    article: dict[str, Any]
) -> list[dict[str, Any]]:

    references: list[dict[str, Any]] = []

    section = "Introduction"

    for block in article["content"]:

        block_type = block.get("type")

        if block_type == "heading":

            heading = block.get(
                "text", ""
            ).strip()

            if (
                heading
                and heading.casefold()
                != article["title"].casefold()
            ):

                section = heading

        elif block_type == "image":

            image_url = block.get("url")

            image_id = block.get("image_id")

            if not isinstance(image_url, str):
                continue

            if not image_url.startswith(
                ("https://", "http://")
            ):
                continue

            if image_id is None:
                continue

            references.append({
                "article_id": article_id,
                "image_id": str(image_id),
                "image_url": image_url,
                "section": section,
                "alt_text": block.get("alt") or ""
            })

    return references


def synchronize_image_registry() -> dict[str, int]:

    connection = connect_database()

    try:

        initialize_image_registry(connection)

        rows = connection.execute("""
            SELECT
                article_id,
                content_json

            FROM articles

            WHERE status = 'ready'
              AND content_json IS NOT NULL

            ORDER BY article_id
        """).fetchall()

        references: list[dict[str, Any]] = []

        articles_with_images = 0

        # Read and validate all references before
        # replacing the existing associations.
        for row in rows:

            article = json.loads(
                row["content_json"]
            )

            article_references = (
                extract_image_references(
                    row["article_id"],
                    article
                )
            )

            if article_references:

                articles_with_images += 1

            references.extend(
                article_references
            )

        timestamp = current_time()

        new_assets = 0

        unique_urls = {
            reference["image_url"]
            for reference in references
        }

        # Reconcile the registry atomically.
        with connection:

            for image_url in sorted(unique_urls):

                cursor = connection.execute("""
                    INSERT INTO visual_assets (
                        image_url,
                        created_at,
                        updated_at
                    )

                    VALUES (?, ?, ?)

                    ON CONFLICT(image_url)
                    DO NOTHING
                """, (
                    image_url,
                    timestamp,
                    timestamp
                ))

                new_assets += cursor.rowcount

            # Rebuild associations from the
            # current ready article snapshots.
            connection.execute("""
                DELETE FROM article_images
            """)

            connection.executemany("""
                INSERT INTO article_images (
                    article_id,
                    image_id,
                    image_url,
                    section,
                    alt_text
                )

                VALUES (?, ?, ?, ?, ?)
            """, [
                (
                    reference["article_id"],
                    reference["image_id"],
                    reference["image_url"],
                    reference["section"],
                    reference["alt_text"]
                )
                for reference in references
            ])

        return {
            "articles_scanned": len(rows),

            "articles_with_images":
                articles_with_images,

            "image_references": len(references),

            "unique_images": len(unique_urls),

            "duplicate_references":
                len(references) - len(unique_urls),

            "new_assets": new_assets
        }

    finally:

        connection.close()


def get_registry_statistics() -> dict[str, int]:

    connection = connect_database()

    try:

        initialize_image_registry(connection)

        statistics = {
            "pending": 0,
            "downloaded": 0,
            "described": 0,
            "enriched": 0,
            "failed": 0,
            "blocked": 0
        }

        # Count only images currently referenced
        # by at least one article.
        rows = connection.execute("""
            SELECT
                v.status,
                COUNT(*) AS count

            FROM visual_assets v

            WHERE EXISTS (

                SELECT 1

                FROM article_images a

                WHERE a.image_url = v.image_url
            )

            GROUP BY v.status
        """).fetchall()

        for row in rows:

            statistics[row["status"]] = (
                row["count"]
            )

        orphaned = connection.execute("""
            SELECT COUNT(*)

            FROM visual_assets v

            WHERE NOT EXISTS (

                SELECT 1

                FROM article_images a

                WHERE a.image_url = v.image_url
            )
        """).fetchone()

        statistics["orphaned"] = (
            orphaned[0]
        )

        return statistics

    finally:

        connection.close()


def list_images(
    limit: int = 5
) -> None:

    if limit < 1:

        raise ValueError(
            "Limit must be positive."
        )

    connection = connect_database()

    try:

        initialize_image_registry(connection)

        rows = connection.execute("""
            SELECT
                a.article_id,

                articles.title,

                a.image_id,

                a.section,

                a.alt_text,

                a.image_url,

                v.status

            FROM article_images a

            JOIN articles

                ON a.article_id =
                   articles.article_id

            JOIN visual_assets v

                ON a.image_url = v.image_url

            ORDER BY
                a.article_id,
                a.image_id

            LIMIT ?
        """, (
            limit,
        )).fetchall()

        for row in rows:

            print("\n" + "=" * 60)

            print("Article ID:", row["article_id"])

            print("Title:", row["title"])

            print("Section:", row["section"])

            print("Image ID:", row["image_id"])

            print("Alt text:", row["alt_text"])

            print("Status:", row["status"])

            print("URL:", row["image_url"])

    finally:

        connection.close()


def print_statistics() -> None:

    statistics = get_registry_statistics()

    print("\n--- IMAGE PROCESSING STATUS ---")

    for status, count in statistics.items():

        print(
            f"{status.capitalize()}: {count}"
        )

    active_images = sum(
        count

        for status, count in statistics.items()

        if status != "orphaned"
    )

    print(
        "Total active images:",
        active_images
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Knowledge Brain Image Registry"
    )

    parser.add_argument(
        "--stats",
        action="store_true"
    )

    parser.add_argument(
        "--list",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.list < 0:

        parser.error(
            "--list cannot be negative."
        )

    print("\n--- IMAGE REGISTRY ---")

    if not args.stats and not args.list:

        statistics = (
            synchronize_image_registry()
        )

        print(
            "Articles scanned:",
            statistics["articles_scanned"]
        )

        print(
            "Articles containing images:",
            statistics["articles_with_images"]
        )

        print(
            "Image references:",
            statistics["image_references"]
        )

        print(
            "Unique image URLs:",
            statistics["unique_images"]
        )

        print(
            "Duplicate references:",
            statistics["duplicate_references"]
        )

        print(
            "Newly registered images:",
            statistics["new_assets"]
        )

    if args.list:

        list_images(args.list)

    print_statistics()


if __name__ == "__main__":

    main()

