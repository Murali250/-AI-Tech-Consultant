import json

from embeddings import get_model, prepare_text
import numpy as np

from storage import connect_database

from indexer import INDEX_VERSION
from embeddings import MODEL_NAME


def main() -> None:

    connection = connect_database()

    try:

        ready_articles = connection.execute("""
            SELECT COUNT(*)
            FROM articles
            WHERE status = 'ready'
        """).fetchone()[0]

        indexed_articles = connection.execute("""
            SELECT COUNT(DISTINCT c.article_id)
            FROM chunks c
            JOIN articles a
                ON c.article_id = a.article_id
            WHERE a.status = 'ready'
              AND c.content_hash = a.content_hash
              AND c.embedding_model = ?
              AND c.index_version = ?
        """, (
            MODEL_NAME,
            INDEX_VERSION
        )).fetchone()[0]

        total_chunks = connection.execute("""
            SELECT COUNT(*)
            FROM chunks
        """).fetchone()[0]

        vector_bytes = connection.execute("""
            SELECT COALESCE(
                SUM(LENGTH(embedding)), 0
            )
            FROM chunks
        """).fetchone()[0]

        print("\n--- SEARCHABLE KNOWLEDGE ---")

        print("Collected articles:", ready_articles)
        print("Indexed articles:", indexed_articles)

        print(
            "Unindexed articles:",
            ready_articles - indexed_articles
        )

        print("Total stored chunks:", total_chunks)

        print(
            f"Vector storage: "
            f"{vector_bytes / 1024:.2f} KiB"
        )

        row = connection.execute("""
            SELECT
                chunk_id,
                section,
                embedding

            FROM chunks

            LIMIT 1
        """).fetchone()

        if row:

            vector = np.frombuffer(
                row["embedding"],
                dtype="<f4"
            )

            print("\n--- STORED VECTOR VALIDATION ---")

            print("Chunk ID:", row["chunk_id"])
            print("Section:", row["section"])
            print("Dimensions:", vector.shape)
            print("Data type:", vector.dtype)

            print(
                f"Vector magnitude: "
                f"{np.linalg.norm(vector):.6f}"
            )

            print(
                "First 5 values:",
                vector[:5]
            )

            if vector.shape != (384,):

                print("WARNING: Unexpected dimensions.")

            elif not np.isclose(
                np.linalg.norm(vector),
                1.0,
                atol=1e-5
            ):

                print("WARNING: Vector is not normalized.")

            else:

                print("Validation: PASSED")

        print("\n--- COMPLETE INDEX VALIDATION ---")

        model = get_model()

        maximum_tokens = model.max_seq_length

        if maximum_tokens is None:
            raise ValueError(
                "Embedding model has no defined token limit."
            )

        oversized = 0
        invalid_vectors = 0
        largest_chunk = 0
        checked = 0

        rows = connection.execute("""
            SELECT chunk_id, chunk_json, embedding
            FROM chunks
        """)

        for row in rows:

            chunk = json.loads(row["chunk_json"])

            text = prepare_text(chunk)

            tokens = len(
                model.tokenizer.encode(
                    text,
                    add_special_tokens=True,
                    truncation=False
                )
            )

            largest_chunk = max(largest_chunk, tokens)

            if tokens > maximum_tokens:

                oversized += 1

                print(
                    "Oversized chunk:",
                    row["chunk_id"],
                    tokens
                )

            vector = np.frombuffer(
                row["embedding"],
                dtype="<f4"
            )

            if (
                vector.shape != (384,)
                or not np.isfinite(vector).all()
                or not np.isclose(
                    np.linalg.norm(vector),
                    1.0,
                    atol=1e-5
                )
            ):

                invalid_vectors += 1

            checked += 1

        print("Chunks checked:", checked)
        print("Maximum stored tokens:", largest_chunk)
        print("Oversized chunks:", oversized)
        print("Invalid vectors:", invalid_vectors)

        if oversized == 0 and invalid_vectors == 0:

            print("Complete index validation: PASSED")

        else:

            print("Complete index validation: FAILED")

    finally:

        connection.close()


if __name__ == "__main__":
    main()
