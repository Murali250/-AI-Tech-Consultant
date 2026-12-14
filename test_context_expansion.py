from rag import KnowledgeBrain, TOP_K


QUESTION = "How do I import members using a CSV file?"


def main():

    brain = KnowledgeBrain()

    try:

        original = brain.retriever.search(
            QUESTION,
            top_k=TOP_K
        )

        expanded = brain.expand_article_context(
            original
        )

        original_ids = {
            chunk["chunk_id"]
            for chunk in original
        }

        expanded_ids = {
            chunk["chunk_id"]
            for chunk in expanded
        }

        print("\n--- CONTEXT EXPANSION TEST ---")

        print("Original chunks:", len(original))
        print("Expanded chunks:", len(expanded))

        print(
            "Original characters:",
            sum(len(chunk["text"]) for chunk in original)
        )

        print(
            "Expanded characters:",
            sum(len(chunk["text"]) for chunk in expanded)
        )

        print("\n--- EXPANDED EVIDENCE ---")

        for chunk in expanded:

            print(
                chunk["chunk_id"],
                "|",
                chunk["section"]
            )

        required_chunks = {
            "5000558475_2",
            "5000558475_13",
            "5000558475_14",
            "5000558475_15",
            "5000558475_16",
            "5000558475_17"
        }

        assert original_ids.issubset(expanded_ids), (
            "Original evidence was lost."
        )

        assert len(expanded_ids) == len(expanded), (
            "Duplicate chunks found."
        )

        assert len(expanded) <= 24, (
            "Chunk budget exceeded."
        )

        assert sum(
            len(chunk["text"])
            for chunk in expanded
        ) <= 16000, (
            "Character budget exceeded."
        )

        missing = required_chunks - expanded_ids

        assert not missing, (
            f"Required procedural evidence missing: {missing}"
        )

        print("\nOriginal evidence preserved: PASSED")
        print("Duplicate prevention: PASSED")
        print("Context budget: PASSED")
        print("Procedural evidence recovery: PASSED")

        print("\nCONTEXT EXPANSION: PASSED")

    finally:

        brain.close()


if __name__ == "__main__":
    main()