import argparse

from hybrid_retriever import HybridRetriever


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--title",
        required=True
    )

    args = parser.parse_args()

    retriever = HybridRetriever()

    try:

        matches = [
            chunk
            for chunk in retriever.chunks.values()
            if chunk.get("title", "").casefold()
            == args.title.strip().casefold()
        ]

        print("\n--- ARTICLE CHUNK INSPECTION ---")

        print("Article:", args.title)
        print("Matching chunks:", len(matches))

        for index, chunk in enumerate(matches, start=1):

            print("\n" + "=" * 60)

            print("Chunk:", index)
            print("Chunk ID:", chunk["chunk_id"])
            print("Article ID:", chunk["article_id"])

            print(
                "Source type:",
                chunk.get("source_type", "documentation")
            )

            print("Section:", chunk.get("section", ""))

            print("\nContent:\n")
            print(chunk["text"])

        print("\n--- SUMMARY ---")

        print("Total chunks:", len(matches))

        print(
            "Total content characters:",
            sum(
                len(chunk["text"])
                for chunk in matches
            )
        )

    finally:

        retriever.close()


if __name__ == "__main__":
    main()