
import json

from collections import Counter

from storage import connect_database, show_statistics


def main() -> None:

    connection = connect_database()

    try:

        show_statistics(connection)

        rows = connection.execute("""
            SELECT article_id, title, content_json
            FROM articles
            WHERE status = 'ready'
        """).fetchall()

        total_images = 0
        total_attachments = 0
        total_tables = 0
        total_blocks = 0

        articles_with_images = 0
        missing_category = 0
        missing_folder = 0

        unique_image_urls = set()

        categories = Counter()
        image_counts = []

        for row in rows:

            article = json.loads(row["content_json"])

            images = article.get("images", [])
            content = article.get("content", [])
            attachments = article.get("attachments", [])

            total_images += len(images)
            total_blocks += len(content)
            total_attachments += len(attachments)

            if images:

                articles_with_images += 1

                image_counts.append((
                    article["title"],
                    len(images)
                ))

            for image in images:

                if image.get("url"):
                    unique_image_urls.add(image["url"])

            total_tables += sum(
                block["type"] == "table"
                for block in content
            )

            category = article.get("category")

            if category:
                categories[category["name"]] += 1
            else:
                missing_category += 1

            if not article.get("folder"):
                missing_folder += 1

        print("\n--- KNOWLEDGE AUDIT ---")

        print("Collected articles:", len(rows))
        print("Total content blocks:", total_blocks)
        print("Total image references:", total_images)
        print("Unique image URLs:", len(unique_image_urls))
        print("Articles containing images:", articles_with_images)
        print("Total attachments:", total_attachments)
        print("Total tables:", total_tables)
        print("Articles missing category:", missing_category)
        print("Articles missing folder:", missing_folder)

        if rows:

            average = total_images / len(rows)

            print(
                f"Average images per article: {average:.2f}"
            )

        print("\n--- CATEGORY DISTRIBUTION ---")

        for category, count in categories.most_common():
            print(f"{category}: {count}")

        print("\n--- TOP 5 IMAGE-HEAVY ARTICLES ---")

        image_counts.sort(
            key=lambda item: item[1],
            reverse=True
        )

        for title, count in image_counts[:5]:
            print(f"{count} images | {title}")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
