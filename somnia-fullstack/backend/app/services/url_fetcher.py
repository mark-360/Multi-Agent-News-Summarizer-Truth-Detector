"""Lightweight HTML article extractor for Truth Check URL submissions."""

import re
from urllib.parse import urlparse
import httpx
from bs4 import BeautifulSoup

try:
    import trafilatura
except ImportError:
    trafilatura = None


def normalize_url(raw_url: str) -> str:
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Please enter a news link.")
    if not re.match(r"^https?://", cleaned, re.IGNORECASE):
        cleaned = f"https://{cleaned}"
    parsed = urlparse(cleaned)
    if not parsed.netloc or "." not in parsed.netloc:
        raise ValueError("Please enter a valid web address (e.g., https://example.com/story).")
    return cleaned


def _title_from_slug(url: str) -> str:
    parsed = urlparse(url)
    slug = parsed.path.strip("/").split("/")[-1] if parsed.path.strip("/") else parsed.netloc
    slug = re.sub(r"\.[a-z0-9]+$", "", slug, flags=re.IGNORECASE)
    words = re.sub(r"[-_]+", " ", slug).strip()
    if not words:
        return f"Report from {parsed.netloc}"
    return words[0].upper() + words[1:]


def _infer_category(url: str, text: str) -> str:
    blob = f"{url} {text}".lower()
    if any(k in blob for k in ("energy", "solar", "grid", "climate", "science", "power")):
        return "energy"
    if any(k in blob for k in ("market", "trade", "fed", "bank", "tariff", "inflation", "economy")):
        return "tradfi"
    if any(k in blob for k in ("policy", "subsidy", "senate", "parliament", "bill", "ministry")):
        return "policy"
    if any(k in blob for k in ("summit", "treaty", "world", "maritime", "diplomat")):
        return "world"
    return "general"


async def fetch_article_from_url(raw_url: str) -> dict[str, str]:
    """Fetch title and readable text from a URL, falling back gracefully if blocked."""
    url = normalize_url(raw_url)
    parsed = urlparse(url)
    domain = parsed.netloc.lower().removeprefix("www.")

    title = ""
    body_text = ""

    try:
        async with httpx.AsyncClient(
            timeout=12.0,
            follow_redirects=True,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        ) as client:
            resp = await client.get(url)
            if resp.status_code == 200 and "text/html" in resp.headers.get("content-type", ""):
                html = resp.text
                if trafilatura is not None:
                    extracted_text = trafilatura.extract(html, url=str(resp.url), include_comments=False, include_tables=False) or ""
                    meta = trafilatura.extract_metadata(html, url=str(resp.url))
                    if meta and meta.title:
                        title = str(meta.title).strip()
                    if len(extracted_text.strip()) >= 120:
                        body_text = " ".join(extracted_text.split())[:8000]

                soup = BeautifulSoup(html, "html.parser")
                if not title:
                    og_title = soup.find("meta", property="og:title")
                    if og_title and og_title.get("content"):
                        title = og_title["content"].strip()
                    elif soup.title and soup.title.string:
                        title = soup.title.string.strip()
                    elif soup.find("h1"):
                        title = soup.find("h1").get_text(" ", strip=True)

                if not body_text:
                    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                        tag.decompose()
                    paragraphs = [
                        p.get_text(" ", strip=True)
                        for p in soup.find_all("p")
                        if len(p.get_text(" ", strip=True)) > 40
                    ]
                    body_text = " ".join(paragraphs[:20])[:8000]
    except Exception:
        pass

    if not body_text or len(body_text.strip()) < 80:
        raise ValueError(
            f"Could not retrieve readable article text from {domain} "
            "(the page may block automated requests or require JavaScript). Try a direct news article URL."
        )

    if not title:
        title = _title_from_slug(url)

    return {
        "url": url,
        "domain": domain,
        "title": title[:200],
        "text": body_text,
        "category": _infer_category(url, f"{title} {body_text}"),
    }
