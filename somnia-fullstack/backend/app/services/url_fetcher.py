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


BOT_WALL_MARKERS = (
    "security service to protect against malicious bots",
    "challenges.cloudflare.com",
    "verify you are human",
    "enable javascript and cookies to continue",
    "just a moment...",
    "checking your browser before accessing",
)


def _is_bot_wall(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in BOT_WALL_MARKERS)


def _clean_markdown(md: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    lines = [
        ln.strip("#>* -").strip()
        for ln in text.splitlines()
        if len(ln.strip()) > 35 and not ln.strip().startswith(("Image ", "URL Source:", "Published Time:"))
    ]
    return " ".join(" ".join(lines).split())


async def _fetch_via_jina(client: httpx.AsyncClient, url: str) -> tuple[str, str]:
    resp = await client.get(f"https://r.jina.ai/{url}", headers={"Accept": "text/plain"}, timeout=18.0)
    if resp.status_code != 200 or not resp.text:
        return "", ""
    raw = resp.text
    title_match = re.search(r"^Title:\s*(.+)$", raw, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else ""
    body_part = raw.split("Markdown Content:", 1)[1] if "Markdown Content:" in raw else raw
    body = _clean_markdown(body_part)[:8000]
    return title, body


async def fetch_article_from_url(raw_url: str) -> dict[str, str]:
    """Fetch title and readable text from a URL (direct trafilatura/BS4, with Jina Reader fallback)."""
    url = normalize_url(raw_url)
    parsed = urlparse(url)
    domain = parsed.netloc.lower().removeprefix("www.")

    title = ""
    body_text = ""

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
        try:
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

        # Fallback for JS-rendered or datacenter-IP-blocked news sites (Al Jazeera, BBC, CNN on Kaggle)
        if not body_text or len(body_text.strip()) < 120:
            try:
                j_title, j_body = await _fetch_via_jina(client, url)
                if j_body and len(j_body.strip()) >= 120:
                    body_text = j_body
                    if not title and j_title:
                        title = j_title
            except Exception:
                pass

    if not body_text or len(body_text.strip()) < 80 or _is_bot_wall(body_text):
        raise ValueError(
            f"Could not retrieve readable article text from {domain} "
            "(the site blocks automated requests with a bot/CAPTCHA check). "
            "Try another news source such as BBC, Al Jazeera, The Guardian, NPR, or AP News."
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
