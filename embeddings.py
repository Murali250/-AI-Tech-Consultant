
import json
import time

import numpy as np

from pathlib import Path
from functools import lru_cache
from typing import Any

from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:

    return SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )


def prepare_text(chunk: dict[str, Any]) -> str:

    return (
        f"Title: {chunk['title']}\n"
        f"Category: {chunk['category']}\n"
        f"Folder: {chunk['folder']}\n"
        f"Section: {chunk['section']}\n"
        f"Content: {chunk['text']}"
    )


def generate_embeddings(
    texts: list[str]
) -> np.ndarray:

    model = get_model()

    return model.encode(
        texts,
        batch_size=8,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )


def main() -> None:

    chunks = json.loads(
        Path("data/sample_chunks.json").read_text(
            encoding="utf-8"
        )
    )

    print("\n--- EMBEDDING EXPERIMENT ---")
    print("Model:", MODEL_NAME)
    print("Total chunks:", len(chunks))

    # Load the model once
    start = time.monotonic()

    model = get_model()

    load_time = time.monotonic() - start

    print(f"Model loading time: {load_time:.2f}s")
    maximum_tokens = model.max_seq_length
  
    if maximum_tokens is None:
        raise ValueError(
            "Embedding model has no defined token limit."
        )

    print("Maximum tokens:", maximum_tokens)

    # Prepare chunks with their context
    texts = [
        prepare_text(chunk)
        for chunk in chunks
    ]

    # Check actual token lengths
    print("\n--- TOKEN LENGTHS ---")

    for chunk, text in zip(chunks, texts):

        tokens = model.tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        )

        print(
            chunk["chunk_id"],
            "| Tokens:", len(tokens)
        )

        if len(tokens) > maximum_tokens:

            print(
                "WARNING: This chunk exceeds "
                "the model's token limit."
            )

    # Generate article embeddings
    start = time.monotonic()

    vectors = generate_embeddings(texts)

    elapsed = time.monotonic() - start

    print("\n--- EMBEDDING RESULTS ---")

    print("Vector shape:", vectors.shape)
    print("Data type:", vectors.dtype)
    print("Memory usage:", vectors.nbytes, "bytes")
    print(f"Embedding time: {elapsed:.2f}s")

    print("\nFirst 10 values of the first embedding:")

    print(vectors[0][:10])

    # Test semantic similarity
    questions = [
        "How many levels of categories can I import?",
        "What columns should my CSV file contain?",
        "What happens if I delete existing categories?",
        "How do I configure email forwarding?"
    ]

    print("\n--- SEMANTIC SEARCH TEST ---")

    for question in questions:

        query_vector = generate_embeddings(
            [question]
        )[0]

        scores = vectors @ query_vector

        ranked_indices = np.argsort(scores)[::-1]

        print("\nQuestion:", question)

        for index in ranked_indices:

            print(
                f"Score: {scores[index]:.4f}",
                "|",
                chunks[index]["section"]
            )

    print("\nEmbedding experiment complete.")


if __name__ == "__main__":
    main()
