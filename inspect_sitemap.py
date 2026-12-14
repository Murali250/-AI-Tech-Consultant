import httpx

SITEMAP_URL = (
    "https://support.brilliantdirectories.com"
    "/support/sitemap.xml"
)

def main() -> None:
    response = httpx.get(
        SITEMAP_URL,
        timeout=30.0,
        follow_redirects=True
    )

    print("Status Code:", response.status_code)
    print("Content Type:", response.headers.get("content-type"))

    response.raise_for_status()

    print("\nSitemap Content:\n")
    print(response.text[:5000])


if __name__ == "__main__":
    main()