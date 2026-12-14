

import json

import rag
from rag import KnowledgeBrain


QUESTION = "How do I import members using a CSV file?"


def main():

    brain = KnowledgeBrain()

    try:

        results = brain.retriever.search(
            QUESTION,
            top_k=rag.TOP_K
        )

        sources = brain.build_context(results)

        print("\n--- RETRIEVED EVIDENCE ---")

        for source in sources:

            print(
                f"\n[{source['source_id']}] "
                f"{source['title']}"
            )

            print("Type:", source["source_type"])
            print("Section:", source["section"])
            print("Content:", source["text"])

        print("\n--- RAW MODEL RESPONSE ---")

        result = brain.call_model(
            QUESTION,
            sources
        )

        print(
            json.dumps(
                result["response"],
                indent=2,
                ensure_ascii=False
            )
        )

        print("\n--- TOKEN USAGE ---")

        print(
            json.dumps(
                result.get("usage", {}),
                indent=2
            )
        )

        print("\n--- VALIDATION ---")

        try:

            validated = brain.validate_response(
                result["response"],
                sources
            )

            print("Validation: PASSED")
            print(validated["answer"])

        except ValueError as error:

            print("Validation: FAILED")
            print("Reason:", error)

    finally:

        brain.close()


if __name__ == "__main__":

    main()
