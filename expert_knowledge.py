
import json
import hashlib

from typing import Any

import numpy as np

from storage import connect_database

from embeddings import (
    MODEL_NAME,
    prepare_text,
    generate_embeddings
)

from indexer import ensure_token_limit

from expert_tasks import initialize_expert_tasks


EXPERT_INDEX_VERSION = "1"

EMBEDDING_DIMENSION = 384


def initialize_expert_index(connection) -> None:

    initialize_expert_tasks(connection)

    with connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS expert_embeddings (

                chunk_id TEXT PRIMARY KEY,

                task_id INTEGER NOT NULL,

                chunk_json TEXT NOT NULL,

                content_hash TEXT NOT NULL,

                embedding BLOB NOT NULL,

                embedding_model TEXT NOT NULL,

                index_version TEXT NOT NULL,

                FOREIGN KEY(task_id)
                    REFERENCES expert_tasks(task_id)

            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_expert_embedding_task

            ON expert_embeddings(task_id)
        """)


def calculate_content_hash(
    task: dict[str, Any]
) -> str:

    content = json.dumps(
        {
            "question": task["question"],
            "answer": task["expert_answer"],
            "expert": task["expert_name"],
            "reviewer": task["reviewer_name"],
            "approved_at": task["approved_at"]
        },
        ensure_ascii=False,
        sort_keys=True
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def create_expert_chunks(
    task: dict[str, Any]
) -> list[dict[str, Any]]:

    task_id = task["task_id"]

    content_hash = calculate_content_hash(task)

    content = (
        f"Question: {task['question']}\n\n"
        f"Approved expert answer:\n"
        f"{task['expert_answer']}"
    )

    chunk = {
        "chunk_id": f"expert_{task_id}_1",

        "article_id": f"expert_{task_id}",

        "title": task["question"],

        "category": "Expert Knowledge",

        "folder": "Approved Human Answers",

        "section": "Verified Expert Answer",

        "text": content,

        "images": [],

        "url": f"urn:expert-task:{task_id}",

        "content_hash": content_hash,

        "source_type": "human_expert",

        "task_id": task_id,

        "expert_name": task["expert_name"],

        "reviewer_name": task["reviewer_name"],

        "approved_at": task["approved_at"]
    }

    return ensure_token_limit([chunk])


def synchronize_expert_knowledge() -> dict[str, int]:

    connection = connect_database()

    indexed_tasks = 0

    skipped_tasks = 0

    try:

        initialize_expert_index(connection)

        # Remove cached knowledge that is no longer
        # associated with an approved task.
        with connection:

            connection.execute("""
                DELETE FROM expert_embeddings

                WHERE task_id NOT IN (
                    SELECT task_id
                    FROM expert_tasks
                    WHERE status = 'approved'
                )
            """)

        rows = connection.execute("""
            SELECT *

            FROM expert_tasks

            WHERE status = 'approved'

            ORDER BY task_id
        """).fetchall()

        for row in rows:

            task = dict(row)

            task_id = task["task_id"]

            # Prevent explicitly labelled test data
            # from becoming searchable knowledge.
            if (
                task["question"].casefold().startswith("[test")
                or
                (task["expert_answer"] or "")
                .casefold().startswith("[test")
            ):

                with connection:

                    connection.execute("""
                        DELETE FROM expert_embeddings
                        WHERE task_id = ?
                    """, (task_id,))

                skipped_tasks += 1

                continue

            content_hash = calculate_content_hash(task)

            cached = connection.execute("""
                SELECT
                    content_hash,
                    embedding_model,
                    index_version

                FROM expert_embeddings

                WHERE task_id = ?
            """, (
                task_id,
            )).fetchall()

            if cached and all(

                item["content_hash"] == content_hash

                and item["embedding_model"] == MODEL_NAME

                and item["index_version"] ==
                    EXPERT_INDEX_VERSION

                for item in cached

            ):

                skipped_tasks += 1

                continue

            chunks = create_expert_chunks(task)

            texts = [
                prepare_text(chunk)
                for chunk in chunks
            ]

            vectors = generate_embeddings(texts)

            if vectors.shape != (
                len(chunks),
                EMBEDDING_DIMENSION
            ):

                raise ValueError(
                    "Invalid expert embedding dimensions."
                )

            records = []

            for chunk, vector in zip(chunks, vectors):

                if not np.isfinite(vector).all():

                    raise ValueError(
                        "Invalid expert embedding values."
                    )

                if not np.isclose(
                    np.linalg.norm(vector),
                    1.0,
                    atol=1e-5
                ):

                    raise ValueError(
                        "Expert embedding is not normalized."
                    )

                records.append((
                    chunk["chunk_id"],

                    task_id,

                    json.dumps(
                        chunk,
                        ensure_ascii=False
                    ),

                    content_hash,

                    vector.astype("<f4").tobytes(),

                    MODEL_NAME,

                    EXPERT_INDEX_VERSION
                ))

            # Replace previous embeddings atomically.
            with connection:

                connection.execute("""
                    DELETE FROM expert_embeddings
                    WHERE task_id = ?
                """, (
                    task_id,
                ))

                connection.executemany("""
                    INSERT INTO expert_embeddings (

                        chunk_id,

                        task_id,

                        chunk_json,

                        content_hash,

                        embedding,

                        embedding_model,

                        index_version
                    )

                    VALUES (?, ?, ?, ?, ?, ?, ?)

                """, records)

            indexed_tasks += 1

        total_chunks = connection.execute("""
            SELECT COUNT(*)

            FROM expert_embeddings e

            JOIN expert_tasks t
                ON e.task_id = t.task_id

            WHERE t.status = 'approved'
        """).fetchone()[0]

        return {
            "indexed_tasks": indexed_tasks,
            "skipped_tasks": skipped_tasks,
            "expert_chunks": total_chunks
        }

    finally:

        connection.close()


def load_expert_chunks() -> list[dict[str, Any]]:

    # Automatically synchronize approved knowledge
    # whenever the retrieval engine initializes.
    synchronize_expert_knowledge()

    connection = connect_database()

    try:

        rows = connection.execute("""
            SELECT
                e.chunk_json,
                e.embedding

            FROM expert_embeddings e

            JOIN expert_tasks t
                ON e.task_id = t.task_id

            WHERE t.status = 'approved'

              AND e.embedding_model = ?

              AND e.index_version = ?

            ORDER BY e.chunk_id

        """, (
            MODEL_NAME,
            EXPERT_INDEX_VERSION
        )).fetchall()

        return [
            {
                "chunk": json.loads(
                    row["chunk_json"]
                ),

                "embedding": np.frombuffer(
                    row["embedding"],
                    dtype="<f4"
                )
            }
            for row in rows
        ]

    finally:

        connection.close()


def main() -> None:

    print("\n--- EXPERT KNOWLEDGE INDEX ---")

    statistics = synchronize_expert_knowledge()

    print(
        "Newly indexed expert tasks:",
        statistics["indexed_tasks"]
    )

    print(
        "Skipped expert tasks:",
        statistics["skipped_tasks"]
    )

    print(
        "Searchable expert chunks:",
        statistics["expert_chunks"]
    )


if __name__ == "__main__":

    main()
