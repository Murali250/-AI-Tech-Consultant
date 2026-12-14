
import json
import time
import httpx

from pathlib import Path
from urllib.robotparser import RobotFileParser
from urllib.parse import urlparse

from extractor import extract_article


USER_AGENT = "KnowledgeBrain"
ROBOTS_URL = "https://support.brilliantdirectories.com/robots.txt"
HOST = "support.brilliantdirectories.com"

SAMPLE_SIZE = 5
REQUEST_DELAY = 3


def main() -> None:

    # Load our existing knowledge inventory
    pages = json.loads(
        Path("data/sitemap.json").read_text(
            encoding="utf-8"
        )
    )

    articles = [
        page for page in pages
        if page["type"] == "article"
    ]

    print("Total sitemap pages:", len(pages))
    print("Total articles:", len(articles))

    successful = 0
    failed = 0
    skipped = 0

    with httpx.Client(
        timeout=30.0,
        follow_redirects=False,
        headers={"User-Agent": USER_AGENT}
    ) as client:

        # Read crawling rules once
        robots = client.get(ROBOTS_URL)
        robots.raise_for_status()

        parser = RobotFileParser()
        parser.parse(robots.text.splitlines())

        crawl_delay = parser.crawl_delay(USER_AGENT)

        delay: float = max(
            REQUEST_DELAY,
            float(crawl_delay) if crawl_delay is not None else 0.0
        )

        for article in articles[:SAMPLE_SIZE]:

            url = article["url"]

            print("\n" + "-" * 50)
            print("Testing:", url)

            if (
                urlparse(url).hostname != HOST
                or urlparse(url).scheme != "https"
                or not parser.can_fetch(USER_AGENT, url)
            ):
                print("Skipped: URL not permitted.")
                skipped += 1
                continue

            time.sleep(delay)

            try:
                response = client.get(url)

                if response.status_code == 429:
                    print("Rate limited. Stopping validation.")
                    failed += 1
                    break

                response.raise_for_status()

                result = extract_article(
                    response.text,
                    url
                )

                if not result["content"]:
                    raise ValueError("Empty article content.")

                print("Title:", result["title"])
                print("Content blocks:", len(result["content"]))
                print("Images:", len(result["images"]))
                print("Links:", len(result["links"]))
                print("Status: SUCCESS")

                successful += 1

            except (httpx.HTTPError, ValueError) as error:
                print("Status: FAILED")
                print("Reason:", error)

                failed += 1

    print("\n--- VALIDATION SUMMARY ---")
    print("Total available articles:", len(articles))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Skipped:", skipped)


if __name__ == "__main__":
    main()
