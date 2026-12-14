
import json
import time
import argparse
import sqlite3

from datetime import datetime, timezone
from typing import Any

import numpy as np

from storage import connect_database
from chunker import create_chunks

from embeddings import (
    MODEL_NAME,
    get_model,
    prepare_text,
    generate_embeddings
)

from image_registry import initialize_image_registry

from visual_enrichment import (
    enrich_article,
    load_visual_descriptions
)


INDEX_VERSION = "1"

EMBEDDING_DIMENSION = 384


def initialize_index(
    connection: sqlite3.Connection
) -> None:

    with connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS chunks (

                chunk_id TEXT PRIMARY KEY,

                article_id TEXT NOT NULL,

                section TEXT NOT NULL,

                text TEXT NOT NULL,

                chunk_json TEXT NOT NULL,

                content_hash TEXT NOT NULL,

                knowledge_hash TEXT,

                embedding BLOB NOT NULL,

                embedding_model TEXT NOT NULL,

                index_version TEXT NOT NULL,

                indexed_at TEXT NOT NULL,

                FOREIGN KEY(article_id)
                    REFERENCES articles(article_id)
                    ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_chunks_article_id
            ON chunks(article_id)
        """)

        # Safely upgrade our existing database.
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(chunks)"
            )
        }

        if "knowledge_hash" not in columns:

            connection.execute("""
                ALTER TABLE chunks
                ADD COLUMN knowledge_hash TEXT
            """)

            print(
                "Added knowledge_hash column."
            )


def count_tokens(text: str) -> int:

    model = get_model()

    tokens = model.tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False
    )

    return len(tokens)


def ensure_token_limit(
    chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:

    model = get_model()

    maximum = model.max_seq_length

    if maximum is None:
        raise ValueError(
            "Embedding model has no defined token limit."
        )

    valid_chunks: list[dict[str, Any]] = []

    for chunk in chunks:

        def fits(text: str) -> bool:

            candidate = {
                **chunk,
                "text": text
            }

            return count_tokens(
                prepare_text(candidate)
            ) <= maximum

        text = chunk["text"]

        # Preserve chunks that already fit.
        if fits(text):

            valid_chunks.append(chunk)
            continue

        # Check whether metadata alone exceeds
        # the available token budget.
        if not fits(""):

            raise ValueError(
                "Chunk metadata exceeds token limit: "
                f"{chunk['chunk_id']}"
            )

        parts: list[str] = []

        remaining = text

        while remaining:

            # Finish immediately if the remaining
            # content fits within the token limit.
            if fits(remaining):

                parts.append(remaining)
                break

            # Find a character boundary that fits
            # within the model's token limit.
            low = 1
            high = len(remaining)
            best = 0

            while low <= high:

                middle = (low + high) // 2

                candidate = remaining[:middle]

                if fits(candidate):

                    best = middle
                    low = middle + 1

                else:

                    high = middle - 1

            if best == 0:

                raise ValueError(
                    "Unable to fit even one character: "
                    f"{chunk['chunk_id']}"
                )

            # Prefer a natural whitespace boundary
            # when it does not waste much space.
            boundary = max(
                remaining.rfind(" ", 0, best),
                remaining.rfind("\n", 0, best),
                remaining.rfind("\t", 0, best)
            )

            if boundary >= best * 0.7:

                proposed = boundary + 1

                if fits(remaining[:proposed]):

                    best = proposed

            part = remaining[:best]

            # Final validation before accepting.
            if not fits(part):

                raise ValueError(
                    "Split chunk exceeds token limit."
                )

            parts.append(part)

            remaining = remaining[best:]

        # Verify that splitting lost no content.
        if "".join(parts) != text:

            raise ValueError(
                "Content was lost during token splitting."
            )

        for number, part in enumerate(
            parts,
            start=1
        ):

            valid_chunks.append({
                **chunk,

                "chunk_id": (
                    f"{chunk['chunk_id']}"
                    f"_part{number}"
                ),

                "text": part
            })

    return valid_chunks



def create_visual_chunks(
    article: dict[str, Any],
    article_id: str,
    original_hash: str
) -> list[dict[str, Any]]:

    visual_chunks: list[dict[str, Any]] = []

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

            description = block.get(
                "description"
            )

            provenance = block.get(
                "visual_provenance"
            )

            if not description or not provenance:

                continue

            image_id = block["image_id"]

            visual_chunks.append({
                "chunk_id": (
                    f"{article_id}_visual_{image_id}"
                ),

                "article_id": article_id,

                "title": article["title"],

                "category": (
                    article.get("category") or {}
                ).get("name", ""),

                "folder": (
                    article.get("folder") or {}
                ).get("name", ""),

                "section": (
                    f"AI screenshot interpretation: "
                    f"{section}"
                ),

                "text": description,

                "images": [
                    {
                        "image_id": image_id,

                        "url": block["url"],

                        "description": description,

                        "visual_provenance": provenance
                    }
                ],

                "url": article["url"],

                "content_hash": original_hash,

                "source_type": "screenshot_interpretation",

                "visual_provenance": provenance
            })

    return visual_chunks


def get_unindexed_articles(
    connection: sqlite3.Connection,
    limit: int | None
) -> list[dict[str, Any]]:

    rows = connection.execute("""
        SELECT
            article_id,
            content_json,
            content_hash

        FROM articles

        WHERE status = 'ready'
          AND content_json IS NOT NULL

        ORDER BY article_id
    """).fetchall()

    pending: list[dict[str, Any]] = []

    for row in rows:

        article_id = row["article_id"]

        original_hash = row["content_hash"]

        article = json.loads(
            row["content_json"]
        )

        descriptions = load_visual_descriptions(
            connection,
            article_id
        )

        enriched = enrich_article(
            article,
            descriptions
        )

        # Articles without visual enrichment
        # retain their existing knowledge identity.
        if enriched["visual_count"] == 0:

            knowledge_hash = original_hash

        else:

            knowledge_hash = enriched[
                "content_hash"
            ]

        indexed = connection.execute("""
            SELECT

                COUNT(*) AS total,

                COUNT(
                    CASE WHEN

                        content_hash = ?

                        AND COALESCE(
                            knowledge_hash,
                            content_hash
                        ) = ?

                        AND embedding_model = ?

                        AND index_version = ?

                    THEN 1 END
                ) AS matching

            FROM chunks

            WHERE article_id = ?
        """, (
            original_hash,
            knowledge_hash,
            MODEL_NAME,
            INDEX_VERSION,
            article_id
        )).fetchone()

        if (
            indexed["total"] > 0
            and indexed["total"]
                == indexed["matching"]
        ):

            continue

        pending.append({
            "article_id": article_id,

            "article": article,

            "enriched": enriched,

            "original_hash": original_hash,

            "knowledge_hash": knowledge_hash
        })

        if (
            limit is not None
            and len(pending) >= limit
        ):

            break

    return pending


def save_chunks(
    connection: sqlite3.Connection,
    article_record: dict[str, Any],
    chunks: list[dict[str, Any]],
    vectors: np.ndarray
) -> None:

    if not chunks:

        raise ValueError(
            "Article produced no searchable chunks."
        )

    if vectors.shape != (
        len(chunks),
        EMBEDDING_DIMENSION
    ):

        raise ValueError(
            "Invalid embedding dimensions."
        )

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    records = []

    for chunk, vector in zip(
        chunks,
        vectors
    ):

        if not np.isfinite(vector).all():

            raise ValueError(
                "Invalid embedding values."
            )

        if not np.isclose(
            np.linalg.norm(vector),
            1.0,
            atol=1e-5
        ):

            raise ValueError(
                "Embedding is not normalized."
            )

        chunk["content_hash"] = (
            article_record["original_hash"]
        )

        chunk["knowledge_hash"] = (
            article_record["knowledge_hash"]
        )

        records.append((
            chunk["chunk_id"],

            article_record["article_id"],

            chunk["section"],

            chunk["text"],

            json.dumps(
                chunk,
                ensure_ascii=False
            ),

            article_record["original_hash"],

            article_record["knowledge_hash"],

            vector.astype("<f4").tobytes(),

            MODEL_NAME,

            INDEX_VERSION,

            timestamp
        ))

    # Replace all chunks belonging to one article
    # in a single transaction.
    with connection:

        connection.execute("""
            DELETE FROM chunks

            WHERE article_id = ?
        """, (
            article_record["article_id"],
        ))

        connection.executemany("""
            INSERT INTO chunks (

                chunk_id,

                article_id,

                section,

                text,

                chunk_json,

                content_hash,

                knowledge_hash,

                embedding,

                embedding_model,

                index_version,

                indexed_at
            )

            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """, records)


def index_articles(
    limit: int | None = None
) -> None:

    connection = connect_database()

    indexed_articles = 0

    indexed_chunks = 0

    indexed_visual_chunks = 0

    failed_articles = 0

    start = time.monotonic()

    try:

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        initialize_index(connection)

        initialize_image_registry(connection)

        pending = get_unindexed_articles(
            connection,
            limit
        )

        print(
            "Articles requiring indexing:",
            len(pending)
        )

        for number, record in enumerate(
            pending,
            start=1
        ):

            article = record["article"]

            article_id = record["article_id"]

            try:

                # Preserve original documentation chunks.
                documentation_chunks = create_chunks(
                    article
                )

                for chunk in documentation_chunks:

                    chunk["source_type"] = (
                        "documentation"
                    )

                # Add separate visual knowledge chunks.
                visual_chunks = create_visual_chunks(
                    article=record["enriched"],

                    article_id=article_id,

                    original_hash=record["original_hash"]
                )

                chunks = ensure_token_limit(
                    documentation_chunks
                    + visual_chunks
                )

                texts = [
                    prepare_text(chunk)
                    for chunk in chunks
                ]

                vectors = generate_embeddings(
                    texts
                )

                save_chunks(
                    connection,
                    record,
                    chunks,
                    vectors
                )

                visual_count = sum(
                    chunk.get("source_type")
                    == "screenshot_interpretation"
                    for chunk in chunks
                )

                indexed_articles += 1

                indexed_chunks += len(chunks)

                indexed_visual_chunks += visual_count

                print(
                    f"[{number}/{len(pending)}] "
                    f"{article['title']} | "
                    f"Chunks: {len(chunks)} | "
                    f"Visual: {visual_count}"
                )

            except ValueError as error:

                failed_articles += 1

                print(
                    "Indexing failed:",
                    article_id,
                    error
                )

    except KeyboardInterrupt:

        print("\nIndexing interrupted.")

    finally:

        total_chunks = connection.execute("""
            SELECT COUNT(*) FROM chunks
        """).fetchone()[0]

        connection.close()

        print("\n--- INDEXING SUMMARY ---")

        print(
            "Articles indexed:",
            indexed_articles
        )

        print(
            "Chunks indexed:",
            indexed_chunks
        )

        print(
            "Visual chunks indexed:",
            indexed_visual_chunks
        )

        print(
            "Failed articles:",
            failed_articles
        )

        print(
            "Total article chunks:",
            total_chunks
        )

        print(
            f"Elapsed time: "
            f"{time.monotonic() - start:.2f}s"
        )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Knowledge Brain Indexer"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if (
        args.limit is not None
        and args.limit < 1
    ):

        parser.error(
            "--limit must be positive."
        )

    print("\n--- KNOWLEDGE INDEXER ---")

    index_articles(
        limit=args.limit
    )


if __name__ == "__main__":

    main()
