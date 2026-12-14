
import argparse
import time
import asyncio
import httpx

from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from extractor import extract_article

from storage import (
    connect_database,
    initialize_database,
    save_article,
    show_statistics
)


HOST = "support.brilliantdirectories.com"

ROBOTS_URL = f"https://{HOST}/robots.txt"

USER_AGENT = "KnowledgeBrain"

REQUEST_DELAY = 3.0


def get_pending_articles(
    connection,
    limit: int,
    retry_failed: bool
) -> list:

    status = "failed" if retry_failed else "pending"

    return connection.execute("""
        SELECT article_id, url
        FROM articles
        WHERE status = ?
        ORDER BY article_id
        LIMIT ?
    """, (status, limit)).fetchall()


def mark_failed(
    connection,
    article_id: str,
    error: str
) -> None:

    with connection:
        connection.execute("""
            UPDATE articles
            SET status = 'failed',
                error = ?
            WHERE article_id = ?
        """, (error, article_id))


async def crawl(
    limit: int,
    retry_failed: bool = False
) -> None:

    connection = connect_database()

    started_at = time.monotonic()

    successful = 0
    failed = 0

    try:

        initialize_database(connection)

        articles = get_pending_articles(
            connection,
            limit,
            retry_failed
        )

        if not articles:
            print("No matching articles to process.")
            return

        print("\n--- KNOWLEDGE CRAWLER ---")
        print("Batch size:", len(articles))

        async with httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=False,
            headers={"User-Agent": USER_AGENT}
        ) as client:

            # Check crawling permissions
            robots_response = await client.get(
                ROBOTS_URL
            )

            robots_response.raise_for_status()

            parser = RobotFileParser()

            parser.parse(
                robots_response.text.splitlines()
            )

            delay = max(
                REQUEST_DELAY,
                parser.crawl_delay(USER_AGENT) or 0
            )

            print("Request delay:", delay, "seconds")

            for index, article in enumerate(
                articles, start=1
            ):

                article_id = article["article_id"]
                url = article["url"]

                print(f"\n[{index}/{len(articles)}]")
                print("Article ID:", article_id)

                # Validate the source and permissions
                parsed_url = urlparse(url)

                if (
                    parsed_url.hostname != HOST
                    or parsed_url.scheme != "https"
                    or not parser.can_fetch(
                        USER_AGENT, url
                    )
                ):

                    mark_failed(
                        connection,
                        article_id,
                        "URL not permitted"
                    )

                    failed += 1

                    print("Skipped: URL not permitted.")

                    continue

                # Avoid rapid consecutive requests
                await asyncio.sleep(delay)

                try:

                    response = await client.get(url)

                    # Respect rate limits and server blocks
                    if response.status_code in (
                        403, 429, 503
                    ):

                        print(
                            "Server returned:",
                            response.status_code
                        )

                        print(
                            "Stopping crawl to protect "
                            "the source server."
                        )

                        break

                    response.raise_for_status()

                    # Reuse our existing extractor
                    result = extract_article(
                        response.content,
                        url
                    )

                    useful_content = any(
                        block["type"] in (
                            "text", "table", "image"
                        )
                        for block in result["content"]
                    )

                    if not useful_content:
                        raise ValueError(
                            "Article has no useful content."
                        )

                    # Save immediately
                    save_article(
                        connection,
                        result
                    )

                    successful += 1

                    print("Title:", result["title"])
                    print("Images:", len(result["images"]))
                    print("Status: READY")

                except (
                    httpx.HTTPError,
                    ValueError
                ) as error:

                    mark_failed(
                        connection,
                        article_id,
                        str(error)
                    )

                    failed += 1

                    print("Status: FAILED")
                    print("Reason:", error)

    finally:

        elapsed = time.monotonic() - started_at

        print("\n--- CRAWLING SUMMARY ---")
        print("Successful:", successful)
        print("Failed:", failed)
        print(f"Elapsed time: {elapsed:.2f} seconds")

        show_statistics(connection)

        connection.close()


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Knowledge Brain Crawler"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum articles to process"
    )

    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry previously failed articles"
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive")

    try:

        asyncio.run(
            crawl(
                limit=args.limit,
                retry_failed=args.retry_failed
            )
        )

    except KeyboardInterrupt:

        print(
            "\nCrawler stopped by user. "
            "Previously saved articles remain safe."
        )

    except httpx.HTTPError as error:

        print("\nNetwork error:", error)


if __name__ == "__main__":
    main()
