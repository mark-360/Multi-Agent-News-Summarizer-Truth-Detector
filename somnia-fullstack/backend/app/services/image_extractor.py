"""Extract and validate original publisher images from news article URLs with MongoDB caching.

Extraction priority:
1. Open Graph: og:image / og:image:secure_url
2. Twitter Card: twitter:image / twitter:image:src
3. Schema.org JSON-LD: image / thumbnailUrl
4. RSS feed linked from the page (<link rel="alternate" type="application/rss+xml">):
   media:content / media:thumbnail / enclosure[type^="image/"]
"""

from datetime import datetime, timezone
import json
import re
from typing import Any, Optional
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import httpx
from pymongo.asynchronous.database import AsyncDatabase

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
}

_IMAGE_EXT_RE = re.compile(r"\.(jpe?g|png|webp|avif|gif)(\?|$)", re.IGNORECASE)
_BAD_IMAGE_RE = re.compile(
    r"(1x1|spacer|pixel|blank|transparent|favicon|sprite|\.svg(\?|$))",
    re.IGNORECASE,
)


def _normalize_candidate(base_url: str, raw_url: Optional[str]) -> Optional[str]:
    if not raw_url or not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned or cleaned.startswith("data:"):
        return None
    resolved = urljoin(base_url, cleaned)
    parsed = urlparse(resolved)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    if _BAD_IMAGE_RE.search(resolved):
        return None
    return resolved


def _extract_from_jsonld(obj: Any, base_url: str, out: list[str]) -> None:
    if isinstance(obj, list):
        for item in obj:
            _extract_from_jsonld(item, base_url, out)
        return
    if not isinstance(obj, dict):
        return

    for key in ("image", "thumbnailUrl"):
        val = obj.get(key)
        if isinstance(val, str):
            norm = _normalize_candidate(base_url, val)
            if norm:
                out.append(norm)
        elif isinstance(val, dict):
            for sub in ("url", "contentUrl"):
                norm = _normalize_candidate(base_url, val.get(sub))
                if norm:
                    out.append(norm)
        elif isinstance(val, list):
            for entry in val:
                if isinstance(entry, str):
                    norm = _normalize_candidate(base_url, entry)
                    if norm:
                        out.append(norm)
                elif isinstance(entry, dict):
                    for sub in ("url", "contentUrl"):
                        norm = _normalize_candidate(base_url, entry.get(sub))
                        if norm:
                            out.append(norm)

    if "@graph" in obj:
        _extract_from_jsonld(obj["@graph"], base_url, out)


def _extract_html_candidates(
    soup: BeautifulSoup, page_url: str
) -> tuple[list[str], Optional[str], Optional[str]]:
    """Return (ordered_candidate_urls, site_name, rss_url)."""
    candidates: list[str] = []

    def add_meta(attrs_list: list[dict[str, str]]) -> None:
        for attrs in attrs_list:
            for tag in soup.find_all("meta", attrs=attrs):
                norm = _normalize_candidate(page_url, tag.get("content"))
                if norm and norm not in candidates:
                    candidates.append(norm)

    # 1. Open Graph
    add_meta([{"property": "og:image:secure_url"}, {"property": "og:image"}, {"name": "og:image"}])

    # 2. Twitter Card
    add_meta([
        {"name": "twitter:image"},
        {"property": "twitter:image"},
        {"name": "twitter:image:src"},
        {"property": "twitter:image:src"},
    ])

    # 3. Schema.org JSON-LD
    ld_candidates: list[str] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_json = script.string or script.get_text()
        if not raw_json or not raw_json.strip():
            continue
        try:
            parsed = json.loads(raw_json)
            _extract_from_jsonld(parsed, page_url, ld_candidates)
        except Exception:
            continue
    for norm in ld_candidates:
        if norm not in candidates:
            candidates.append(norm)

    # Publisher site_name for attribution
    site_name: Optional[str] = None
    site_tag = soup.find("meta", attrs={"property": "og:site_name"}) or soup.find(
        "meta", attrs={"name": "application-name"}
    )
    if site_tag and site_tag.get("content"):
        site_name = site_tag["content"].strip()[:80]

    # Linked RSS feed (fallback #4)
    rss_url: Optional[str] = None
    rss_link = soup.find(
        "link",
        attrs={
            "rel": lambda r: r and "alternate" in (r if isinstance(r, list) else [r]),
            "type": re.compile(r"application/(rss|atom)\+xml", re.I),
        },
    )
    if rss_link and rss_link.get("href"):
        rss_url = urljoin(page_url, rss_link["href"].strip())

    return candidates, site_name, rss_url


async def _extract_rss_image(
    client: httpx.AsyncClient, rss_url: str, article_url: str
) -> Optional[str]:
    """Check an article's linked RSS feed for media:content / media:thumbnail / enclosure."""
    try:
        resp = await client.get(rss_url, headers=_HEADERS, timeout=4.0)
        if resp.status_code >= 400:
            return None
        root = ET.fromstring(resp.text)
    except Exception:
        return None

    target_path = urlparse(article_url).path.rstrip("/").lower()
    for item in root.findall(".//item"):
        link_el = item.find("link")
        item_link = (link_el.text or "").strip() if link_el is not None else ""
        if not item_link or urlparse(item_link).path.rstrip("/").lower() != target_path:
            continue

        # Search media:content, media:thumbnail, enclosure
        for child in item:
            tag_lower = child.tag.lower()
            if tag_lower.endswith("content") or tag_lower.endswith("thumbnail"):
                url_attr = child.attrib.get("url")
                norm = _normalize_candidate(article_url, url_attr)
                if norm:
                    return norm
            if tag_lower.endswith("enclosure"):
                enc_type = (child.attrib.get("type") or "").lower()
                if enc_type.startswith("image/"):
                    norm = _normalize_candidate(article_url, child.attrib.get("url"))
                    if norm:
                        return norm
    return None


async def _validate_image_url(client: httpx.AsyncClient, image_url: str) -> bool:
    """Verify image URL is reachable and serves an image content-type."""
    try:
        resp = await client.head(image_url, headers=_HEADERS, timeout=4.0)
        if resp.status_code in (403, 405, 400):
            resp = await client.get(
                image_url,
                headers={**_HEADERS, "Range": "bytes=0-2048"},
                timeout=4.0,
            )
        if resp.status_code >= 400:
            return False
        ctype = (resp.headers.get("content-type") or "").lower()
        if ctype.startswith("image/"):
            return "svg" not in ctype
        return bool(_IMAGE_EXT_RE.search(image_url))
    except Exception:
        return False


def _default_attribution(article_url: str, fallback_source: Optional[str] = None) -> str:
    if fallback_source and fallback_source.strip():
        return fallback_source.strip()
    host = (urlparse(article_url).netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host or "Original Publisher"


def _extract_article_text(soup: BeautifulSoup) -> Optional[str]:
    """Extract clean multi-paragraph article text from the original publisher page."""
    # Work on a shallow copy of content container so we don't mutate meta tags
    container = soup.find("article") or soup.find("main") or soup.body or soup
    if container is None:
        return None

    paragraphs: list[str] = []
    seen: set[str] = set()
    for p in container.find_all("p"):
        # Skip nav/footer/aside/form boilerplate
        if p.find_parent(["nav", "footer", "header", "aside", "form", "script", "style"]):
            continue
        txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        if len(txt) < 45:
            continue
        key = txt.lower()
        if key in seen:
            continue
        seen.add(key)
        paragraphs.append(txt)
        if sum(len(x) for x in paragraphs) >= 3800 or len(paragraphs) >= 14:
            break

    if not paragraphs:
        return None
    full_text = "\n\n".join(paragraphs)[:4000]
    return full_text if len(full_text) >= 120 else None


async def extract_article_metadata(
    article_url: str,
    db: Optional[AsyncDatabase] = None,
    fallback_source: Optional[str] = None,
) -> dict[str, Optional[str]]:
    """Fetch, validate, and cache an article's image, attribution, and full body text.

    Returns {"image_url": ..., "image_attribution": ..., "full_text": ...}.
    """
    clean_url = (article_url or "").strip()
    if not clean_url or not clean_url.startswith(("http://", "https://")):
        return {"image_url": None, "image_attribution": None, "full_text": None}

    # Check persistent MongoDB cache first (only hit cache if full_text key was already checked)
    if db is not None:
        cached = await db["image_cache"].find_one({"url": clean_url})
        if cached is not None and "full_text" in cached:
            return {
                "image_url": cached.get("image_url"),
                "image_attribution": cached.get("image_attribution"),
                "full_text": cached.get("full_text"),
            }

    found_url: Optional[str] = None
    attribution: Optional[str] = None
    full_text: Optional[str] = None

    try:
        async with httpx.AsyncClient(timeout=5.5, follow_redirects=True) as client:
            resp = await client.get(clean_url, headers=_HEADERS)
            if resp.status_code < 400 and resp.text:
                final_url = str(resp.url)
                soup = BeautifulSoup(resp.text[:300_000], "html.parser")
                candidates, site_name, rss_url = _extract_html_candidates(soup, final_url)
                full_text = _extract_article_text(soup)

                for cand in candidates[:5]:
                    if await _validate_image_url(client, cand):
                        found_url = cand
                        break

                if not found_url and rss_url:
                    rss_cand = await _extract_rss_image(client, rss_url, final_url)
                    if rss_cand and await _validate_image_url(client, rss_cand):
                        found_url = rss_cand

                if found_url:
                    attribution = site_name or _default_attribution(final_url, fallback_source)
    except Exception:
        found_url = None
        attribution = None
        full_text = None

    if db is not None:
        await db["image_cache"].update_one(
            {"url": clean_url},
            {
                "$set": {
                    "url": clean_url,
                    "image_url": found_url,
                    "image_attribution": attribution,
                    "full_text": full_text,
                    "checked_at": datetime.now(timezone.utc).isoformat(),
                }
            },
            upsert=True,
        )

    return {
        "image_url": found_url,
        "image_attribution": attribution,
        "full_text": full_text,
    }


async def get_article_image(
    article_url: str,
    db: Optional[AsyncDatabase] = None,
    fallback_source: Optional[str] = None,
) -> dict[str, Optional[str]]:
    """Backward-compatible wrapper returning image_url and image_attribution."""
    meta = await extract_article_metadata(
        article_url, db=db, fallback_source=fallback_source
    )
    return {
        "image_url": meta.get("image_url"),
        "image_attribution": meta.get("image_attribution"),
    }
