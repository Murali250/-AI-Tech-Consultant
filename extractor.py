
import json
import hashlib

from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import (
    BeautifulSoup,
    NavigableString,
    Tag,
    Comment
)


ARTICLE_URL = (
    "https://support.brilliantdirectories.com"
    "/support/solutions/articles/"
    "5000558401-how-to-import-categories-via-csv-file"
)


def extract_metadata(
    soup: BeautifulSoup,
    url: str
) -> dict[str, Any]:

    category = None
    folder = None
    attachments = []

    # Extract article relationships
    for link in soup.select(".breadcrumb a[href]"):

        link_url = urljoin(url, link["href"])
        path = urlparse(link_url).path.rstrip("/")
        name = link.get_text(" ", strip=True)

        if "/solutions/folders/" in path:

            folder = {
                "id": path.split("/")[-1],
                "name": name,
                "url": link_url
            }

        elif (
            path.startswith("/support/solutions/")
            and path.split("/")[-1].isdigit()
        ):

            category = {
                "id": path.split("/")[-1],
                "name": name.removeprefix("Section: "),
                "url": link_url
            }

    # Extract downloadable attachment references
    for link in soup.select(
        "div[id$='-attachments'] a[href]"
    ):

        attachments.append({
            "name": (
                link.get("title")
                or link.get_text(" ", strip=True)
            ),
            "url": urljoin(url, link["href"])
        })

    return {
        "category": category,
        "folder": folder,
        "attachments": attachments
    }


def extract_article(
    html: str | bytes,
    url: str
) -> dict[str, Any]:

    soup = BeautifulSoup(html, "html.parser")

    article_body = soup.select_one("#article-body")
    title_tag = soup.find("h1")

    if title_tag is None or article_body is None:
        raise ValueError("Article structure not found.")

    title = title_tag.get_text(" ", strip=True)

    metadata = extract_metadata(soup, url)

    # Remove unnecessary elements
    for tag in article_body.select(
        "script, style, noscript, .the-article-link"
    ):
        tag.decompose()

    content = []
    images = []
    text_buffer = []

    def flush_text() -> None:

        text = " ".join(
            " ".join(text_buffer).split()
        )

        text_buffer.clear()

        if text:
            content.append({
                "type": "text",
                "text": text
            })

    def walk(node: Any) -> None:

        # Ignore HTML comments
        if isinstance(node, Comment):
            return

        if isinstance(node, NavigableString):
            text_buffer.append(str(node))
            return

        if not isinstance(node, Tag):
            return

        # Preserve headings
        if node.name in (
            "h1", "h2", "h3", "h4", "h5", "h6"
        ):

            flush_text()

            content.append({
                "type": "heading",
                "level": int(node.name[1]),
                "text": node.get_text(" ", strip=True)
            })

            return

        # Preserve images in their original positions
        if node.name == "img":

            flush_text()

            src = node.get("data-src") or node.get("src")

            if not src:
                return

            image_url = urljoin(url, src)

            if not image_url.startswith(
                ("http://", "https://")
            ):
                return

            image = {
                "type": "image",
                "image_id": len(images) + 1,
                "url": image_url,
                "alt": node.get("alt") or "",
                "description": None
            }

            images.append(image)
            content.append(image)

            return

        # Preserve tables as structured rows
        if node.name == "table":

            flush_text()

            rows = []

            for row in node.find_all("tr"):

                cells = row.find_all(
                    ["th", "td"],
                    recursive=False
                )

                if cells:
                    rows.append([
                        cell.get_text(" ", strip=True)
                        for cell in cells
                    ])

            if rows:
                content.append({
                    "type": "table",
                    "rows": rows
                })

            # Preserve images located inside tables
            for image_tag in node.find_all("img"):
                walk(image_tag)

            return

        # Preserve natural text boundaries
        is_block = node.name in (
            "p", "div", "li", "br",
            "tr", "td", "th", "section"
        )

        if is_block:
            flush_text()

        for child in node.children:
            walk(child)

        if is_block:
            flush_text()

    walk(article_body)
    flush_text()

    # Preserve useful article links
    links = []

    for link in article_body.select("a[href]"):

        absolute_url = urljoin(url, link["href"])

        if absolute_url.startswith(
            ("http://", "https://")
        ):

            links.append({
                "text": link.get_text(" ", strip=True),
                "url": absolute_url
            })

    # Create the structured knowledge record
    article = {
        "title": title,
        "url": url,
        "category": metadata["category"],
        "folder": metadata["folder"],
        "content": content,
        "images": images,
        "links": links,
        "attachments": metadata["attachments"]
    }

    # Calculate content fingerprint
    hash_input = json.dumps(
        article,
        sort_keys=True,
        ensure_ascii=False
    )

    article["content_hash"] = hashlib.sha256(
        hash_input.encode("utf-8")
    ).hexdigest()

    return article


def main() -> None:

    html = Path(
        "data/sample_article.html"
    ).read_bytes()

    article = extract_article(html, ARTICLE_URL)

    output_file = Path("data/sample_article.json")

    output_file.write_text(
        json.dumps(
            article,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n--- ARTICLE EXTRACTION ---")
    print("Title:", article["title"])
    print("Category:", article["category"])
    print("Folder:", article["folder"])
    print("Content blocks:", len(article["content"]))
    print("Images:", len(article["images"]))
    print("Links:", len(article["links"]))
    print("Attachments:", len(article["attachments"]))

    tables = [
        block for block in article["content"]
        if block["type"] == "table"
    ]

    print("Tables:", len(tables))
    print("Content hash:", article["content_hash"])

    print("\n--- ATTACHMENTS ---")

    for attachment in article["attachments"]:
        print(attachment)

    print("\nArticle saved to:", output_file)


if __name__ == "__main__":
    main()
