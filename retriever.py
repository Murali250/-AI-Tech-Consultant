
import json
import time
import argparse

from typing import Any

import numpy as np

from storage import connect_database

from embeddings import (
    MODEL_NAME,
    generate_embeddings
)

from indexer import INDEX_VERSION

from expert_knowledge import load_expert_chunks


EMBEDDING_DIMENSION = 384


class KnowledgeRetriever:

    def __init__(self) -> None:

        self.chunks: list[dict[str, Any]] = []

        self.vectors: np.ndarray = np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32
        )

        self.documentation_count = 0

        self.expert_count = 0

        self.load_index()

    def validate_vector(
        self,
        vector: np.ndarray
    ) -> None:

        if vector.shape != (EMBEDDING_DIMENSION,):

            raise ValueError(
                "Invalid embedding dimensions."
            )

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

    def load_index(self) -> None:

        connection = connect_database()

        try:

            rows = connection.execute("""
                SELECT
                    c.chunk_json,
                    c.embedding

                FROM chunks c

                JOIN articles a
                    ON c.article_id = a.article_id

                WHERE a.status = 'ready'

                  AND c.content_hash = a.content_hash

                  AND c.embedding_model = ?

                  AND c.index_version = ?

                ORDER BY c.chunk_id

            """, (
                MODEL_NAME,
                INDEX_VERSION
            )).fetchall()

        finally:

            connection.close()

        chunks: list[dict[str, Any]] = []

        vectors: list[np.ndarray] = []

        # STEP 1: Load official documentation.
        for row in rows:

            chunk = json.loads(
                row["chunk_json"]
            )

            chunk.setdefault("source_type", "documentation")

            vector = np.frombuffer(
                row["embedding"],
                dtype="<f4"
            )

            self.validate_vector(vector)

            chunks.append(chunk)

            vectors.append(vector)

        documentation_count = len(chunks)

        # STEP 2: Load approved expert knowledge.
        expert_records = load_expert_chunks()

        for record in expert_records:

            chunk = record["chunk"]

            vector = record["embedding"]

            self.validate_vector(vector)

            chunks.append(chunk)

            vectors.append(vector)

        expert_count = len(expert_records)

        if not vectors:

            raise ValueError(
                "No searchable knowledge found."
            )

        # STEP 3: Combine both knowledge sources.
        self.chunks = chunks

        self.vectors = np.stack(vectors, axis=0, out=None)

        self.documentation_count = documentation_count

        self.expert_count = expert_count

    def search(
        self,
        question: str,
        top_k: int = 5
    ) -> list[dict[str, Any]]:

        question = question.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty."
            )

        if top_k < 1:

            raise ValueError(
                "top_k must be positive."
            )

        query_vector = generate_embeddings(
            [question]
        )[0]

        self.validate_vector(query_vector)

        scores = self.vectors @ query_vector

        ranked_indices = np.argsort(
            scores
        )[::-1][:top_k]

        results: list[dict[str, Any]] = []

        for index in ranked_indices:

            chunk = self.chunks[int(index)]

            results.append({
                **chunk,
                "score": float(scores[index])
            })

        return results


def print_results(
    results: list[dict[str, Any]]
) -> None:

    for rank, result in enumerate(
        results,
        start=1
    ):

        print("\n" + "=" * 60)

        print("Rank:", rank)

        print(
            f"Similarity: {result['score']:.4f}"
        )

        print(
            "Source type:",
            result.get(
                "source_type",
                "documentation"
            )
        )

        print("Title:", result["title"])

        print("Section:", result["section"])

        print("Category:", result["category"])

        print("Folder:", result["folder"])

        print("Source:", result["url"])

        if result.get("source_type") == "human_expert":

            print(
                "Expert task:",
                result["task_id"]
            )

            print(
                "Expert:",
                result["expert_name"]
            )

            print(
                "Reviewer:",
                result["reviewer_name"]
            )

            print(
                "Approved:",
                result["approved_at"]
            )

        print(
            "Associated images:",
            len(result["images"])
        )

        print("\nEvidence:")

        print(
            result["text"]
            or "[No extracted text]"
        )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Knowledge Brain Retrieval Engine"
    )

    parser.add_argument(
        "--query",
        type=str,
        default=None
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.top_k < 1:

        parser.error(
            "--top-k must be positive."
        )

    print("\n--- KNOWLEDGE RETRIEVAL ENGINE ---")

    start = time.monotonic()

    retriever = KnowledgeRetriever()

    elapsed = time.monotonic() - start

    print(
        "Documentation chunks:",
        retriever.documentation_count
    )

    print(
        "Approved expert chunks:",
        retriever.expert_count
    )

    print(
        "Total searchable chunks:",
        len(retriever.chunks)
    )

    print(
        "Vector matrix:",
        retriever.vectors.shape
    )

    print(
        f"Index loading time: {elapsed:.4f}s"
    )

    def run_search(question: str) -> None:

        start = time.monotonic()

        results = retriever.search(
            question,
            top_k=args.top_k
        )

        elapsed = time.monotonic() - start

        print_results(results)

        print("\n--- RETRIEVAL PERFORMANCE ---")

        print(
            f"Search time: {elapsed:.4f}s"
        )

        print(
            "Results returned:",
            len(results)
        )

    if args.query is not None:

        run_search(args.query)

        return

    print("\nEnter a question to search knowledge.")

    print("Type 'exit' to quit.")

    while True:

        try:

            question = input(
                "\nQuestion: "
            ).strip()

            if question.lower() in (
                "exit",
                "quit"
            ):

                break

            if question:

                run_search(question)

        except (KeyboardInterrupt, EOFError):

            break

        except ValueError as error:

            print("Error:", error)

    print("\nRetrieval session closed.")


if __name__ == "__main__":

    main()
