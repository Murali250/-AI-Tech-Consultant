
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup


BASE_URL = "https://support.brilliantdirectories.com"


def main() -> None:

    html = Path("data/sample_article.html").read_bytes()

    soup = BeautifulSoup(html, "html.parser")

    # 1. Discover breadcrumbs
    print("\n--- BREADCRUMBS ---")

    breadcrumbs = soup.select(
        "[class*='breadcrumb'], "
        "[id*='breadcrumb']"
    )

    for element in breadcrumbs:

        print("Tag:", element.name)
        print("Class:", element.get("class"))
        print("ID:", element.get("id"))
        print("Text:", element.get_text(" ", strip=True))

        for link in element.select("a[href]"):

            print({
                "text": link.get_text(" ", strip=True),
                "url": urljoin(BASE_URL, link["href"])
            })

    # 2. Discover category and folder links
    print("\n--- CATEGORY AND FOLDER LINKS ---")

    seen = set()

    for link in soup.select("a[href]"):

        href = link["href"]
        text = link.get_text(" ", strip=True)

        if "/support/solutions/" in href:

            if "/articles/" in href:
                continue

            url = urljoin(BASE_URL, href)

            if url not in seen:

                seen.add(url)

                print({
                    "text": text,
                    "url": url
                })

    # 3. Discover downloadable attachments
    print("\n--- ATTACHMENTS ---")

    attachments = soup.select(
        "div[id$='-attachments']"
    )

    for container in attachments:

        print("Container ID:", container.get("id"))

        for link in container.select("a[href]"):

            print({
                "name": link.get_text(" ", strip=True),
                "url": urljoin(BASE_URL, link["href"])
            })

    # 4. Inspect article tables
    print("\n--- TABLES ---")

    article_body = soup.select_one("#article-body")

    if article_body is None:
        raise ValueError("Article body not found.")

    tables = article_body.find_all("table")

    print("Total tables:", len(tables))

    for index, table in enumerate(tables, start=1):

        print(f"\nTable {index}")

        for row in table.find_all("tr"):

            cells = row.find_all(["th", "td"])

            print([
                cell.get_text(" ", strip=True)
                for cell in cells
            ])

    print("\nMetadata inspection complete.")


if __name__ == "__main__":
    main()
