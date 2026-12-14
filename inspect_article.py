
import httpx
from bs4 import BeautifulSoup
from pathlib import Path
from urllib.robotparser import RobotFileParser


ARTICLE_URL = (
    "https://support.brilliantdirectories.com"
    "/support/solutions/articles/"
    "5000558401-how-to-import-categories-via-csv-file"
)

ROBOTS_URL = (
    "https://support.brilliantdirectories.com/robots.txt"
)

USER_AGENT = "KnowledgeBrain"


def main() -> None:

    with httpx.Client(
        timeout=30.0,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT}
    ) as client:

        # Check the website's crawling rules
        robots = client.get(ROBOTS_URL)

        print("\n--- CRAWLING RULES ---")
        print("Status:", robots.status_code)

        if robots.status_code == 200:
            print(robots.text)

            parser = RobotFileParser()
            parser.parse(robots.text.splitlines())

            if not parser.can_fetch(USER_AGENT, ARTICLE_URL):
                print("Article crawling is not allowed.")
                return

        elif robots.status_code not in (404, 410):
            print("Crawling rules could not be verified.")
            return

        # Download one article
        response = client.get(ARTICLE_URL)
        response.raise_for_status()

    soup = BeautifulSoup(response.content, "html.parser")

    print("\n--- PAGE INFORMATION ---")
    print("Status:", response.status_code)
    print("Title:", soup.title.get_text(strip=True)
          if soup.title else "Not found")

    print("\n--- HEADINGS ---")

    for heading in soup.find_all(["h1", "h2", "h3"]):
        print(
            heading.name,
            ":",
            heading.get_text(" ", strip=True)
        )

    print("\n--- CONTENT CONTAINERS ---")

    for tag in soup.select(
        "main, article, [class*='article'], [id*='article']"
    ):
        print({
            "tag": tag.name,
            "id": tag.get("id"),
            "class": tag.get("class"),
            "text_length": len(tag.get_text(strip=True))
        })

    print("\n--- IMAGES ---")

    images = soup.find_all("img")

    print("Total page images:", len(images))

    for image in images:
        print({
            "src": image.get("src"),
            "data-src": image.get("data-src"),
            "alt": image.get("alt")
        })

    # Save the original HTML for inspection
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    output_file = data_dir / "sample_article.html"
    output_file.write_bytes(response.content)

    print("\nHTML saved to:", output_file)


if __name__ == "__main__":
    main()
