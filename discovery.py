
import json
import httpx
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import Counter
from urllib.parse import urlparse


SITEMAP_URL = (
    "https://support.brilliantdirectories.com"
    "/support/sitemap.xml"
)

NAMESPACE = {
    "sm": "http://www.sitemaps.org/schemas/sitemap/0.9"
}


def classify_url(url: str) -> str:
    path = urlparse(url).path.rstrip("/")

    if "/solutions/articles/" in path:
        return "article"

    if "/solutions/folders/" in path:
        return "folder"

    if path.startswith("/support/solutions/"):
        if path.split("/")[-1].isdigit():
            return "category"

    return "other"


def discover_pages() -> list[dict]:
    response = httpx.get(
        SITEMAP_URL,
        timeout=30.0,
        follow_redirects=True
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    pages = []

    for entry in root.findall("sm:url", NAMESPACE):

        url = entry.findtext("sm:loc", namespaces=NAMESPACE)

        last_modified = entry.findtext(
            "sm:lastmod",
            namespaces=NAMESPACE
        )

        if not url:
            continue

        page = {
            "url": url,
            "type": classify_url(url),
            "last_modified": last_modified
        }

        pages.append(page)

    return pages


def main() -> None:
    pages = discover_pages()

    if not pages:
        raise RuntimeError("No pages found in the sitemap.")

    counts = Counter(page["type"] for page in pages)

    print("\n--- Knowledge Discovery ---")
    print(f"Total pages: {len(pages)}")

    for page_type, count in sorted(counts.items()):
        print(f"{page_type.capitalize()}: {count}")

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    output_file = data_dir / "sitemap.json"

    output_file.write_text(
        json.dumps(pages, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\nInventory saved to: {output_file}")

    print("\nFirst 5 article URLs:")

    articles = [
        page for page in pages
        if page["type"] == "article"
    ]

    for article in articles[:5]:
        print(article["url"])


if __name__ == "__main__":
    main()
