
import re
import sys
import json
import time
import argparse
import subprocess
import xml.etree.ElementTree as ET

from datetime import datetime, timezone
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from storage import connect_database
from extractor import extract_article


HOST = "support.brilliantdirectories.com"

BASE_URL = f"https://{HOST}"

SITEMAP_URL = f"{BASE_URL}/support/sitemap.xml"

USER_AGENT = "KnowledgeBrain"

REQUEST_DELAY = 3.0

DEFAULT_LIMIT = 100

NAMESPACE = {
    "sm": "http://www.sitemaps.org/schemas/sitemap/0.9"
}


def current_time() -> str:

    return datetime.now(timezone.utc).isoformat()


def valid_url(url: str) -> bool:

    parsed = urlparse(url)

    return (
        parsed.scheme == "https"
        and parsed.netloc == HOST
    )


def initialize_sync(connection) -> None:

    columns = {
        row["name"]

        for row in connection.execute(
            "PRAGMA table_info(articles)"
        )
    }

    if "missing_since" not in columns:

        with connection:

            connection.execute("""
                ALTER TABLE articles
                ADD COLUMN missing_since TEXT
            """)


def load_robots(client):

    response = client.get(
        f"{BASE_URL}/robots.txt"
    )

    response.raise_for_status()

    robots = RobotFileParser()

    robots.parse(
        response.text.splitlines()
    )

    delay = max(
        REQUEST_DELAY,

        float(
            robots.crawl_delay(USER_AGENT)
            or 0
        )
    )

    return robots, delay


def fetch_sitemap(client, robots, delay):

    if not robots.can_fetch(
        USER_AGENT,
        SITEMAP_URL
    ):

        raise ValueError(
            "Sitemap access is disallowed."
        )

    time.sleep(delay)

    response = client.get(SITEMAP_URL)

    response.raise_for_status()

    root = ET.fromstring(response.content)

    if root.tag != (
        "{http://www.sitemaps.org/"
        "schemas/sitemap/0.9}urlset"
    ):

        raise ValueError(
            "Unexpected sitemap structure."
        )

    articles = {}

    for item in root.findall(
        "sm:url",
        NAMESPACE
    ):

        url = item.findtext(
            "sm:loc",
            default="",
            namespaces=NAMESPACE
        ).strip()

        if not valid_url(url):
            continue

        match = re.search(
            r"/solutions/articles/(\d+)(?:-|/|$)",
            urlparse(url).path
        )

        if not match:
            continue

        article_id = match.group(1)

        last_modified = item.findtext(
            "sm:lastmod",
            namespaces=NAMESPACE
        )

        if (
            article_id in articles
            and articles[article_id]["url"] != url
        ):

            raise ValueError(
                "Conflicting sitemap URLs for article "
                + article_id
            )

        articles[article_id] = {
            "article_id": article_id,
            "url": url,
            "last_modified": last_modified
        }

    if not articles:

        raise ValueError(
            "No articles discovered in sitemap."
        )

    return articles


def reconcile_sitemap(connection, sitemap):

    rows = connection.execute("""
        SELECT *
        FROM articles
    """).fetchall()

    existing = {
        row["article_id"]: dict(row)
        for row in rows
    }

    active_count = sum(
        row["status"] != "removed"
        for row in existing.values()
    )

    # Protect against incomplete sitemap responses.
    if (
        active_count > 0
        and len(sitemap) < active_count * 0.8
    ):

        raise ValueError(
            "Unexpectedly large sitemap reduction. "
            "Manual review required."
        )

    added = 0

    missing = 0

    removed = 0

    restored = 0

    timestamp = current_time()

    now = datetime.now(timezone.utc)

    with connection:

        for article_id, record in sitemap.items():

            previous = existing.get(article_id)

            if previous is None:

                connection.execute("""
                    INSERT INTO articles (
                        article_id,
                        url,
                        last_modified,
                        status
                    )

                    VALUES (?, ?, ?, 'pending')
                """, (
                    article_id,
                    record["url"],
                    record["last_modified"]
                ))

                added += 1

            else:

                connection.execute("""
                    UPDATE articles

                    SET missing_since = NULL

                    WHERE article_id = ?
                """, (article_id,))

                if previous["status"] == "removed":

                    connection.execute("""
                        UPDATE articles

                        SET status = 'pending'

                        WHERE article_id = ?
                    """, (article_id,))

                    restored += 1

        for article_id, record in existing.items():

            if article_id in sitemap:
                continue

            if record["status"] == "removed":
                continue

            first_missing = record["missing_since"]

            if first_missing is None:

                connection.execute("""
                    UPDATE articles

                    SET missing_since = ?

                    WHERE article_id = ?
                """, (
                    timestamp,
                    article_id
                ))

                missing += 1

                continue

            elapsed = (
                now
                - datetime.fromisoformat(first_missing)
            ).total_seconds()

            # Require absence on separate observations
            # at least 24 hours apart.
            if elapsed >= 86400:

                connection.execute("""
                    UPDATE articles

                    SET status = 'removed'

                    WHERE article_id = ?
                """, (article_id,))

                connection.execute("""
                    DELETE FROM chunks

                    WHERE article_id = ?
                """, (article_id,))

                removed += 1

            else:

                missing += 1

    return {
        "added": added,
        "missing": missing,
        "removed": removed,
        "restored": restored
    }



def select_articles(connection, sitemap, limit):

    rows = connection.execute("""
        SELECT *
        FROM articles
    """).fetchall()

    pending = []
    changed = []
    periodic = []

    for row in rows:

        previous = dict(row)

        article_id = previous["article_id"]

        current = sitemap.get(article_id)

        if current is None:
            continue

        status = previous["status"]

        changed_metadata = (
            previous["last_modified"]
            != current["last_modified"]

            or previous["url"] != current["url"]
        )

        record = {
            **current,
            "previous": previous
        }

        if status == "pending":

            pending.append(record)

        elif changed_metadata:

            changed.append(record)

        elif status in ("ready", "unavailable"):

            periodic.append(record)

    # Prioritize the oldest checked articles
    # within each group.
    changed.sort(
        key=lambda record:
            record["previous"]["fetched_at"] or ""
    )

    periodic.sort(
        key=lambda record:
            record["previous"]["fetched_at"] or ""
    )

    return (
        pending
        + changed
        + periodic
    )[:limit]


def save_article(connection, record, article):

    original_hash = record["previous"]["content_hash"]

    new_hash = article["content_hash"]

    changed = (
        original_hash != new_hash
        or record["previous"]["status"] != "ready"
    )

    with connection:

        connection.execute("""
            UPDATE articles

            SET url = ?,

                title = ?,

                last_modified = ?,

                content_json = ?,

                content_hash = ?,

                fetched_at = ?,

                status = 'ready',

                error = NULL

            WHERE article_id = ?
        """, (
            record["url"],

            article["title"],

            record["last_modified"],

            json.dumps(
                article,
                ensure_ascii=False
            ),

            new_hash,

            current_time(),

            record["article_id"]
        ))

    return changed


def record_failure(connection, record, message):

    previous_status = record["previous"]["status"]

    # Preserve previously collected knowledge
    # when a temporary extraction failure occurs.
    status = (
        "ready"
        if previous_status == "ready"
        else "failed"
    )

    with connection:

        connection.execute("""
            UPDATE articles

            SET status = ?,

                error = ?

            WHERE article_id = ?
        """, (
            status,
            message[:1000],
            record["article_id"]
        ))


def mark_unavailable(connection, record):

    with connection:

        connection.execute("""
            UPDATE articles

            SET status = 'unavailable',

                error = 'HTTP 404',

                fetched_at = ?,

                last_modified = ?,

                url = ?

            WHERE article_id = ?
        """, (
            current_time(),
            record["last_modified"],
            record["url"],
            record["article_id"]
        ))

        connection.execute("""
            DELETE FROM chunks

            WHERE article_id = ?
        """, (
            record["article_id"],
        ))


def synchronize(limit):

    connection = connect_database()

    updated = 0
    unchanged = 0
    failed = 0
    unavailable = 0

    start = time.monotonic()

    try:

        initialize_sync(connection)

        with httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=30.0,
            follow_redirects=False
        ) as client:

            robots, delay = load_robots(client)

            sitemap = fetch_sitemap(
                client,
                robots,
                delay
            )

            print(
                "Current sitemap articles:",
                len(sitemap)
            )

            changes = reconcile_sitemap(
                connection,
                sitemap
            )

            print(
                "Sitemap changes:",
                changes
            )

            candidates = select_articles(
                connection,
                sitemap,
                limit
            )

            print(
                "Articles selected:",
                len(candidates)
            )

            for number, record in enumerate(
                candidates,
                start=1
            ):

                url = record["url"]

                print(
                    f"\n[{number}/{len(candidates)}]",
                    record["article_id"]
                )

                if not valid_url(url):

                    print("Unexpected URL. Skipping.")
                    continue

                if not robots.can_fetch(
                    USER_AGENT,
                    url
                ):

                    print("Disallowed by robots.txt.")
                    continue

                time.sleep(delay)

                try:

                    response = client.get(url)

                    response.raise_for_status()

                    article = extract_article(
                        response.text,
                        url
                    )

                    changed = save_article(
                        connection,
                        record,
                        article
                    )

                    if changed:

                        updated += 1

                        print("Knowledge updated.")

                    else:

                        unchanged += 1

                        print("Content unchanged.")

                except httpx.HTTPStatusError as error:

                    code = error.response.status_code

                    if code == 404:

                        mark_unavailable(
                            connection,
                            record
                        )

                        unavailable += 1

                        print("Article unavailable.")

                        continue

                    if (
                        code in (401, 403, 429)
                        or code >= 500
                        or 300 <= code < 400
                    ):

                        print(
                            "HTTP restriction or temporary "
                            "failure. Stopping:", code
                        )

                        break

                    record_failure(
                        connection,
                        record,
                        f"HTTP {code}"
                    )

                    failed += 1

                except httpx.RequestError as error:

                    print(
                        "Network error. Stopping:",
                        type(error).__name__
                    )

                    break

                except ValueError as error:

                    record_failure(
                        connection,
                        record,
                        str(error)
                    )

                    failed += 1

                    print("Extraction failed:", error)

        print("\n--- SYNCHRONIZATION SUMMARY ---")

        print("Updated or new:", updated)

        print("Unchanged:", unchanged)

        print("Unavailable:", unavailable)

        print("Failed:", failed)

        print(
            "Elapsed:",
            f"{time.monotonic() - start:.2f}s"
        )

    finally:

        connection.close()

    # Reuse our existing ingestion pipeline.
    print("\n--- UPDATING IMAGE REGISTRY ---")

    subprocess.run(
        [sys.executable, "image_registry.py"],
        check=True
    )

    print("\n--- UPDATING SEARCHABLE INDEX ---")

    subprocess.run(
        [sys.executable, "indexer.py"],
        check=True
    )


def main():

    parser = argparse.ArgumentParser(
        description="Knowledge Brain Synchronization"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT
    )

    parser.add_argument(
        "--authorized",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.authorized:

        parser.error(
            "Establish automated acquisition permission."
        )

    if args.limit < 1:

        parser.error(
            "--limit must be positive."
        )

    try:

        synchronize(args.limit)

    except (
        ValueError,
        httpx.HTTPError,
        ET.ParseError,
        subprocess.CalledProcessError
    ) as error:

        print("Synchronization stopped:", error)

        raise SystemExit(1)

    except KeyboardInterrupt:

        print("\nSynchronization interrupted.")

        raise SystemExit(130)


if __name__ == "__main__":

    main()
