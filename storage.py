
import json
import re
import sqlite3

from pathlib import Path
from typing import Any
from datetime import datetime, timezone
from urllib.parse import urlparse


DB_PATH = Path("data/knowledge.db")


def get_article_id(url: str) -> str:
    path = urlparse(url).path

    match = re.search(
        r"/solutions/articles/(\d+)(?:-|/|$)",
        path
    )

    if not match:
        raise ValueError(f"Invalid article URL: {url}")

    return match.group(1)


def connect_database() -> sqlite3.Connection:

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database(
    connection: sqlite3.Connection
) -> None:

    with connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS articles (
                article_id TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                last_modified TEXT,
                title TEXT,
                content_json TEXT,
                content_hash TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                fetched_at TEXT,
                error TEXT
            )
        """)


def register_articles(
    connection: sqlite3.Connection,
    pages: list[dict[str, Any]]
) -> None:

    records = [
        (
            get_article_id(page["url"]),
            page["url"],
            page.get("last_modified")
        )
        for page in pages
        if page["type"] == "article"
    ]

    with connection:
        connection.executemany("""
            INSERT INTO articles (
                article_id,
                url,
                last_modified
            )
            VALUES (?, ?, ?)
            ON CONFLICT(article_id) DO NOTHING
        """, records)


def save_article(
    connection: sqlite3.Connection,
    article: dict[str, Any]
) -> None:

    article_id = get_article_id(article["url"])

    fetched_at = datetime.now(
        timezone.utc
    ).isoformat()

    with connection:
        result = connection.execute("""
            UPDATE articles
            SET title = ?,
                content_json = ?,
                content_hash = ?,
                status = 'ready',
                fetched_at = ?,
                error = NULL
            WHERE article_id = ?
        """, (
            article["title"],
            json.dumps(
                article,
                ensure_ascii=False
            ),
            article["content_hash"],
            fetched_at,
            article_id
        ))

        if result.rowcount == 0:
            raise ValueError(
                f"Article not registered: {article_id}"
            )


def show_statistics(
    connection: sqlite3.Connection
) -> None:

    total = connection.execute("""
        SELECT COUNT(*) FROM articles
    """).fetchone()[0]

    results = connection.execute("""
        SELECT status, COUNT(*) AS count
        FROM articles
        GROUP BY status
    """).fetchall()

    print("\n--- KNOWLEDGE BRAIN MEMORY ---")
    print("Total articles:", total)

    for row in results:
        print(
            f"{row['status'].capitalize()}: "
            f"{row['count']}"
        )

    print("\nDatabase location:", DB_PATH)


def main() -> None:

    pages = json.loads(
        Path("data/sitemap.json").read_text(
            encoding="utf-8"
        )
    )

    sample_article = json.loads(
        Path("data/sample_article.json").read_text(
            encoding="utf-8"
        )
    )

    connection = connect_database()

    try:
        initialize_database(connection)

        register_articles(connection, pages)

        # Import our already extracted sample.
        article_id = get_article_id(
            sample_article["url"]
        )

        existing = connection.execute("""
            SELECT status FROM articles
            WHERE article_id = ?
        """, (article_id,)).fetchone()

        if existing:
             save_article(
              connection,
              sample_article
          )

        show_statistics(connection)

    finally:
        connection.close()


if __name__ == "__main__":
    main()
