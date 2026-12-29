"""Async Newsflash API wrapper with rate-limit tracking, caching, and graceful fallback."""

from datetime import datetime, timezone
import re
from typing import Any, Optional
import httpx

from ..config import settings

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_LATIN_OR_ARABIC_LETTER_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u0600-\u06FF]")
_NON_EN_DIACRITIC_RE = re.compile(r"[áéíóúñçãõàèìòùâêîôûäöüßÁÉÍÓÚÑÇÃÕÀÈÌÒÙÂÊÎÔÛÄÖÜ]")
_WORD_RE = re.compile(r"[a-zA-Z\u00C0-\u024F]+")

_NON_ENGLISH_STOPWORDS = {
    # Spanish / Portuguese
    "el", "la", "los", "las", "del", "por", "para", "con", "una", "unos", "unas",
    "según", "tras", "mientras", "hacia", "contra", "hasta", "desde", "pero", "más",
    "también", "como", "sobre", "entre", "em", "dos", "das", "pelo", "pela", "após",
    "não", "são", "com", "sem", "sob", "volta", "su", "sus", "al",
    # French
    "le", "les", "des", "du", "pour", "dans", "sur", "est", "sont", "sera", "avec",
    "une", "aux", "chez", "mais", "très", "après", "avant", "qui", "que",
    # Indonesian / Malay
    "yang", "dan", "di", "ke", "dari", "untuk", "ini", "itu", "seiring", "ungkap",
    "kasus", "sasar", "polisi", "melemah", "menguat", "rilis", "pasar", "atas",
    "dengan", "akan", "oleh", "pada", "dalam", "telah", "bisa", "harus",
    # German
    "der", "die", "das", "und", "mit", "von", "für", "ist", "auf", "sich", "nicht",
    "ein", "eine", "den", "dem", "zur", "zum",
    # Italian
    "che", "della", "degli", "delle", "sono", "nel", "nella", "sul", "sulla",
    "agli", "dalla", "questo", "questa", "quello",
}


def is_english_or_arabic(
    title: str,
    summary: str = "",
    source_slugs: Optional[list[str]] = None,
    source_lang_map: Optional[dict[str, str]] = None,
) -> bool:
    """Return True only if an article appears to be in English or Arabic."""
    text = f"{title or ''} {summary or ''}".strip()
    if not text:
        return False

    # 1. Arabic script check
    arabic_count = len(_ARABIC_RE.findall(text))
    total_letters = len(_LETTER_RE.findall(text))
    if arabic_count >= 6 or (total_letters > 0 and arabic_count / total_letters >= 0.25):
        return True

    # 2. Source-language metadata check (if all known slugs are non-EN/AR, reject)
    if source_slugs and source_lang_map:
        known_langs = [
            source_lang_map[s.lower()]
            for s in source_slugs
            if s and s.lower() in source_lang_map
        ]
        if known_langs and all(lang not in ("en", "ar") for lang in known_langs):
            return False

    # 3. Reject non-Latin / non-Arabic scripts (CJK, Cyrillic, etc.)
    if total_letters > 0:
        latin_or_ar = len(_LATIN_OR_ARABIC_LETTER_RE.findall(text))
        if latin_or_ar / total_letters < 0.85:
            return False

    # 4. Reject non-English Latin languages (ES, PT, FR, DE, ID, IT, etc.)
    title_words = [w.lower() for w in _WORD_RE.findall(title or "")]
    all_words = [w.lower() for w in _WORD_RE.findall(text)]
    title_non_en = sum(1 for w in title_words if w in _NON_ENGLISH_STOPWORDS)
    total_non_en = sum(1 for w in all_words if w in _NON_ENGLISH_STOPWORDS)
    title_diacritics = len(_NON_EN_DIACRITIC_RE.findall(title or ""))

    if title_non_en >= 2 or total_non_en >= 3:
        return False
    if title_non_en >= 1 and (title_diacritics >= 1 or total_non_en >= 2):
        return False
    if title_diacritics >= 3:
        return False

    return True

_last_rate_limit_remaining: Optional[int] = None


def get_rate_limit_remaining() -> Optional[int]:
    return _last_rate_limit_remaining


def _build_headers() -> dict[str, str]:
    headers = {"Accept": "application/json", "User-Agent": "SOMNIA/1.0"}
    if settings.newsflash_api_key:
        headers["Authorization"] = f"Bearer {settings.newsflash_api_key}"
    return headers


async def _get_json(path: str, params: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    global _last_rate_limit_remaining
    url = f"{settings.newsflash_base_url.rstrip('/')}{path}"
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            for attempt in range(2):
                resp = await client.get(url, params=params, headers=_build_headers())
                remaining = resp.headers.get("X-RateLimit-Remaining")
                if remaining is not None and remaining.isdigit():
                    _last_rate_limit_remaining = int(remaining)
                if resp.status_code == 429:
                    _last_rate_limit_remaining = 0
                    return None
                if resp.status_code >= 500 and attempt == 0:
                    continue
                resp.raise_for_status()
                return resp.json()
    except Exception:
        return None
    return None


async def fetch_highlights(category: Optional[str] = None) -> list[dict[str, Any]]:
    """Fetch /api/highlights (keyless, never counts against rate limit)."""
    params = {"category": category} if category else None
    data = await _get_json("/api/highlights", params=params)
    if not data:
        return []
    if isinstance(data, list):
        return data
    return data.get("events") or data.get("highlights") or []


async def fetch_events(
    q: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = 20,
    min_sources: Optional[int] = None,
    semantic: bool = False,
) -> list[dict[str, Any]]:
    """Fetch /api/events with optional query and category filters."""
    params: dict[str, Any] = {"limit": limit}
    if q:
        params["q"] = q
    if category:
        params["category"] = category
    if min_sources is not None:
        params["min_sources"] = min_sources
    if semantic:
        params["semantic"] = 1
    data = await _get_json("/api/events", params=params)
    if not data:
        return []
    return data.get("events") or []


async def fetch_event_detail(event_id: str) -> Optional[dict[str, Any]]:
    """Fetch /api/events/{event_id} including corroborating articles."""
    return await _get_json(f"/api/events/{event_id}")


async def fetch_sources() -> list[dict[str, Any]]:
    """Fetch /api/sources (keyless, never counts against rate limit)."""
    data = await _get_json("/api/sources")
    if not data:
        return []
    if isinstance(data, list):
        return data
    return data.get("sources") or []


def normalize_newsflash_event(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize Newsflash event payload into SOMNIA's internal event schema."""
    ext_id = str(raw.get("id") or raw.get("external_id") or "")
    title = (raw.get("canonical_title") or raw.get("title") or "Untitled dispatch").strip()
    summary = (raw.get("summary") or title).strip()
    raw_sources = raw.get("sources") or raw.get("source_slugs") or []
    source_slugs = [
        s["slug"] if isinstance(s, dict) and "slug" in s else str(s)
        for s in raw_sources
        if s
    ]
    source_name = raw.get("source_name")
    if not source_name:
        if source_slugs:
            source_name = source_slugs[0].replace("-", " ").title()
        else:
            source_name = "Wire Service"

    published_at = (
        raw.get("last_seen_at")
        or raw.get("first_seen_at")
        or raw.get("published_at")
        or datetime.now(timezone.utc).isoformat()
    )

    articles = []
    for art in raw.get("articles") or []:
        if isinstance(art, dict):
            articles.append(
                {
                    "source": str(art.get("source") or source_name),
                    "title": str(art.get("title") or title),
                    "url": str(art.get("url") or ""),
                    "summary": str(art.get("summary") or ""),
                    "published_at": str(art.get("published_at") or published_at),
                }
            )

    article_url = str(raw.get("url") or "").strip()
    if not article_url and articles:
        article_url = str(articles[0].get("url") or "").strip()

    return {
        "external_id": ext_id,
        "category": str(raw.get("category") or "world").lower(),
        "title": title,
        "summary": summary,
        "url": article_url,
        "source_slugs": source_slugs,
        "source_name": source_name,
        "corroboration": int(raw.get("corroboration") or max(1, len(source_slugs))),
        "confidence": float(raw.get("confidence") or 0.75),
        "published_at": str(published_at),
        "articles": articles,
        "reads_count": int(raw.get("reads_count") or 0),
    }
