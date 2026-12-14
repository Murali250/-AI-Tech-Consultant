
import re
import time
import sqlite3
import argparse

from typing import Any
from collections import defaultdict

from retriever import (
    KnowledgeRetriever,
    print_results
)


RRF_CONSTANT = 60

CANDIDATE_LIMIT = 20


STOP_WORDS = {
    "a", "an", "the", "is", "are",
    "am", "was", "were", "to", "of",
    "in", "on", "at", "for", "and",
    "or", "i", "me", "my", "we",
    "you", "your", "can", "could",
    "how", "what", "which", "where",
    "when", "do", "does", "did",
    "be", "with", "it", "this",
    "that", "have", "has"
}


class HybridRetriever:

    def __init__(self) -> None:

        # Reuse our existing semantic retriever.
        self.semantic = KnowledgeRetriever()

        self.chunks = {
            chunk["chunk_id"]: chunk
            for chunk in self.semantic.chunks
        }

        # Temporary keyword index in memory.
        self.connection = sqlite3.connect(":memory:")

        self.connection.row_factory = sqlite3.Row

        try:
            self.build_keyword_index()

        except Exception:
            self.connection.close()
            raise

    def build_keyword_index(self) -> None:

        with self.connection:

            self.connection.execute("""
                CREATE VIRTUAL TABLE keyword_index
                USING fts5(
                    chunk_id UNINDEXED,
                    title,
                    category,
                    folder,
                    section,
                    content,
                    tokenize = 'porter unicode61'
                )
            """)

            records = [
                (
                    chunk["chunk_id"],
                    chunk["title"],
                    chunk["category"],
                    chunk["folder"],
                    chunk["section"],
                    chunk["text"]
                )
                for chunk in self.chunks.values()
            ]

            self.connection.executemany("""
                INSERT INTO keyword_index (
                    chunk_id,
                    title,
                    category,
                    folder,
                    section,
                    content
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, records)

    def prepare_keyword_query(
        self,
        question: str
    ) -> str:

        words = re.findall(
            r"[^\W_]+",
            question.lower()
        )

        keywords = [
            word for word in words
            if word not in STOP_WORDS
        ]

        # Remove duplicates while preserving order.
        keywords = list(dict.fromkeys(keywords))

        # Limit unusually long keyword queries.
        keywords = keywords[:40]

        return " OR ".join(
            f'"{word}"'
            for word in keywords
        )

    def keyword_search(
        self,
        question: str,
        top_k: int = 20
    ) -> list[dict[str, Any]]:

        if top_k < 1:
            raise ValueError(
                "top_k must be positive."
            )

        query = self.prepare_keyword_query(
            question
        )

        if not query:
            return []

        rows = self.connection.execute("""
            SELECT
                chunk_id,

                bm25(
                    keyword_index,
                    0.0,
                    3.0,
                    1.0,
                    1.0,
                    2.0,
                    1.0
                ) AS keyword_score

            FROM keyword_index

            WHERE keyword_index MATCH ?

            ORDER BY keyword_score ASC, chunk_id

            LIMIT ?

        """, (
            query,
            top_k
        )).fetchall()

        return [
            {
                "chunk_id": row["chunk_id"],
                "keyword_score": float(
                    row["keyword_score"]
                )
            }
            for row in rows
        ]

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

        candidate_limit = max(
            CANDIDATE_LIMIT,
            top_k
        )

        # Search by meaning.
        semantic_results = self.semantic.search(
            question,
            top_k=candidate_limit
        )

        # Search by matching terms.
        keyword_results = self.keyword_search(
            question,
            top_k=candidate_limit
        )

        fusion_scores: dict[str, float] = defaultdict(
            float
        )

        semantic_ranks: dict[str, int] = {}
        keyword_ranks: dict[str, int] = {}

        semantic_scores: dict[str, float] = {}
        keyword_scores: dict[str, float] = {}

        # Add semantic ranking contributions.
        for rank, result in enumerate(
            semantic_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            fusion_scores[chunk_id] += (
                1.0 / (RRF_CONSTANT + rank)
            )

            semantic_ranks[chunk_id] = rank

            semantic_scores[chunk_id] = (
                result["score"]
            )

        # Add keyword ranking contributions.
        for rank, result in enumerate(
            keyword_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            fusion_scores[chunk_id] += (
                1.0 / (RRF_CONSTANT + rank)
            )

            keyword_ranks[chunk_id] = rank

            keyword_scores[chunk_id] = (
                result["keyword_score"]
            )

        ranked_ids = sorted(
            fusion_scores,
            key=lambda chunk_id: (
                -fusion_scores[chunk_id],
                chunk_id
            )
        )

        results: list[dict[str, Any]] = []

        for chunk_id in ranked_ids[:top_k]:

            results.append({
                **self.chunks[chunk_id],

                "score": fusion_scores[chunk_id],

                "semantic_rank": semantic_ranks.get(
                    chunk_id
                ),

                "keyword_rank": keyword_ranks.get(
                    chunk_id
                ),

                "semantic_score": semantic_scores.get(
                    chunk_id
                ),

                "keyword_score": keyword_scores.get(
                    chunk_id
                )
            })

        return results

    def close(self) -> None:

        self.connection.close()


def print_hybrid_results(
    results: list[dict[str, Any]]
) -> None:

    for rank, result in enumerate(
        results,
        start=1
    ):

        print("\n" + "=" * 60)

        print("Rank:", rank)

        print(
            f"Fusion score: {result['score']:.6f}"
        )

        print(
            "Semantic rank:",
            result["semantic_rank"]
        )

        print(
            "Keyword rank:",
            result["keyword_rank"]
        )

        print(
            "Semantic score:",
            result["semantic_score"]
        )

        print(
            "Keyword score:",
            result["keyword_score"]
        )

        print("Title:", result["title"])
        print("Section:", result["section"])
        print("Source:", result["url"])

        print("\nEvidence:")

        print(
            result["text"]
            or "[No extracted text]"
        )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Knowledge Brain Hybrid Retriever"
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

    parser.add_argument(
        "--mode",
        choices=[
            "semantic",
            "keyword",
            "hybrid"
        ],
        default="hybrid"
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error(
            "--top-k must be positive."
        )

    print("\n--- HYBRID RETRIEVAL ENGINE ---")

    start = time.monotonic()

    try:

        retriever = HybridRetriever()

    except sqlite3.OperationalError as error:

        print("SQLite initialization error:", error)

        return

    print(
        "Searchable chunks:",
        len(retriever.chunks)
    )

    print("Mode:", args.mode)

    print(
        f"Initialization time: "
        f"{time.monotonic() - start:.4f}s"
    )

    def run_search(question: str) -> None:

        start = time.monotonic()

        if args.mode == "semantic":

            results = retriever.semantic.search(
                question,
                top_k=args.top_k
            )

        elif args.mode == "keyword":

            keyword_results = retriever.keyword_search(
                question,
                top_k=args.top_k
            )

            results = [
                {
                    **retriever.chunks[
                        result["chunk_id"]
                    ],
                    "score": result["keyword_score"]
                }
                for result in keyword_results
            ]

        else:

            results = retriever.search(
                question,
                top_k=args.top_k
            )

        elapsed = time.monotonic() - start

        if args.mode == "hybrid":

            print_hybrid_results(results)

        elif args.mode == "semantic":

            print_results(results)

        else:

            for rank, result in enumerate(
                results,
                start=1
            ):

                print("\n" + "=" * 60)
                print("Rank:", rank)
                print("BM25 score:", result["score"])
                print("Title:", result["title"])
                print("Section:", result["section"])
                print("Source:", result["url"])
                print("\nEvidence:")
                print(result["text"])

        print("\n--- SEARCH PERFORMANCE ---")

        print("Results:", len(results))

        print(
            f"Search time: {elapsed:.4f}s"
        )

    try:

        if args.query is not None:

            run_search(args.query)

            return

        print("\nEnter a question.")
        print("Type 'exit' to quit.")

        while True:

            try:

                question = input(
                    "\nQuestion: "
                ).strip()

                if question.lower() in (
                    "exit", "quit"
                ):

                    break

                if question:

                    run_search(question)

            except (KeyboardInterrupt, EOFError):

                break

            except ValueError as error:

                print("Error:", error)

    finally:

        retriever.close()

        print("\nSearch session closed.")


if __name__ == "__main__":

    main()
