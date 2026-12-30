"""Feed, Summary, and Story Evidence Room routes."""

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional
from fastapi import APIRouter, HTTPException, Query
from pymongo.asynchronous.database import AsyncDatabase

from ..config import settings
from ..db import get_db
from ..schemas import (
    EssentialGroup,
    FeedResponse,
    StoryDetail,
    StorySummaryItem,
    SummaryResponse,
)
from ..services import analyzer, image_extractor, newsflash_client
from ..services.seed_data import SEED_EVENTS

router = APIRouter(prefix="/api", tags=["events"])
_sync_lock = asyncio.Lock()

TOPIC_CATEGORY_MAP = {
    "world": ["world", "politics", "diplomacy"],
    "trade": ["tradfi", "business", "trade", "markets", "crypto"],
    "energy": ["energy", "science", "health", "tech"],
    "policy": ["policy", "politics", "government", "general"],
}


def _to_story_summary(doc: dict[str, Any]) -> StorySummaryItem:
    return StorySummaryItem(
        id=str(doc["external_id"]),
        external_id=str(doc["external_id"]),
        category=str(doc.get("category") or "world"),
        title=str(doc["title"]),
        nutshell=str(doc.get("nutshell") or doc.get("summary") or doc["title"]),
        source_name=str(doc.get("source_name") or "Wire Service"),
        truth_score=int(doc.get("truth_score", 80)),
        is_propaganda=bool(doc.get("is_propaganda", False)),
        published_at=str(doc.get("published_at") or ""),
        reads_count=int(doc.get("reads_count", 0)),
        image_url=doc.get("image_url"),
        image_attribution=doc.get("image_attribution"),
    )


def _to_story_detail(doc: dict[str, Any]) -> StoryDetail:
    return StoryDetail(
        id=str(doc["external_id"]),
        external_id=str(doc["external_id"]),
        category=str(doc.get("category") or "world"),
        title=str(doc["title"]),
        nutshell=str(doc.get("nutshell") or doc.get("summary") or doc["title"]),
        summary=str(doc.get("summary") or doc.get("nutshell") or doc["title"]),
        full_text=doc.get("full_text") or None,
        corroboration=int(doc.get("corroboration", 1)),
        source_name=str(doc.get("source_name") or "Wire Service"),
        truth_score=int(doc.get("truth_score", 80)),
        is_propaganda=bool(doc.get("is_propaganda", False)),
        flagged_excerpts=doc.get("flagged_excerpts") or [],
        claims=doc.get("claims") or [],
        articles=doc.get("articles") or [],
        published_at=str(doc.get("published_at") or ""),
        reads_count=int(doc.get("reads_count", 0)),
        image_url=doc.get("image_url"),
        image_attribution=doc.get("image_attribution"),
        url=doc.get("url") or None,
    )


async def _get_source_lang_map(db: AsyncDatabase) -> dict[str, str]:
    """Build a slug -> lang lookup map from cached sources."""
    docs = await db["sources"].find({}, {"slug": 1, "lang": 1}).to_list(length=200)
    return {
        str(d["slug"]).lower(): str(d.get("lang") or "en").lower()
        for d in docs
        if d.get("slug")
    }


async def _purge_non_en_ar_events(db: AsyncDatabase) -> int:
    """Remove any cached events that are not in English or Arabic."""
    col = db["events"]
    lang_map = await _get_source_lang_map(db)
    docs = await col.find(
        {}, {"_id": 1, "title": 1, "summary": 1, "source_slugs": 1}
    ).to_list(length=500)
    bad_ids = [
        d["_id"]
        for d in docs
        if not newsflash_client.is_english_or_arabic(
            d.get("title", ""),
            d.get("summary", ""),
            d.get("source_slugs"),
            lang_map,
        )
    ]
    if bad_ids:
        res = await col.delete_many({"_id": {"$in": bad_ids}})
        return int(res.deleted_count)
    return 0


async def upsert_events(db: AsyncDatabase, raw_events: list[dict[str, Any]]) -> int:
    """Analyze and upsert normalized English/Arabic events into MongoDB."""
    col = db["events"]
    lang_map = await _get_source_lang_map(db)
    now_iso = datetime.now(timezone.utc).isoformat()
    count = 0

    analyzed_new = 0
    for raw in raw_events:
        norm = newsflash_client.normalize_newsflash_event(raw)
        if not norm["external_id"]:
            continue
        if not newsflash_client.is_english_or_arabic(
            norm["title"],
            norm["summary"],
            norm["source_slugs"],
            lang_map,
        ):
            continue

        # Skip re-running ML models on stories already analyzed and cached in MongoDB
        existing = await col.find_one({"external_id": norm["external_id"]}, {"_id": 1})
        if existing:
            continue

        if not settings.use_fake_models and analyzed_new >= settings.max_sync_analyze:
            break

        analysis = await asyncio.to_thread(
            analyzer.analyze_story,
            title=norm["title"],
            text=norm["summary"],
            corroboration=norm["corroboration"],
            articles=norm["articles"],
            url=norm.get("url") or "",
            source="feed",
        )
        analyzed_new += 1

        update_doc = {
            "external_id": norm["external_id"],
            "category": norm["category"],
            "title": norm["title"],
            "summary": norm["summary"],
            "nutshell": analysis["nutshell"],
            "source_slugs": norm["source_slugs"],
            "source_name": norm["source_name"],
            "corroboration": norm["corroboration"],
            "confidence": norm["confidence"],
            "truth_score": analysis["truth_score"],
            "is_propaganda": analysis["is_propaganda"],
            "flagged_excerpts": analysis["flagged_excerpts"],
            "claims": analysis["claims"],
            "published_at": norm["published_at"],
            "fetched_at": now_iso,
            "is_daily_summary": True,
        }
        if norm.get("url"):
            update_doc["url"] = norm["url"]
        if norm["articles"]:
            update_doc["articles"] = norm["articles"]

        await col.update_one(
            {"external_id": norm["external_id"]},
            {
                "$set": update_doc,
                "$setOnInsert": {
                    "reads_count": norm["reads_count"],
                    "articles": norm["articles"],
                },
            },
            upsert=True,
        )
        count += 1

    return count


async def sync_events_from_newsflash(
    db: AsyncDatabase,
    q: Optional[str] = None,
    force: bool = False,
) -> int:
    """Sync Newsflash highlights + optional query into MongoDB, respecting TTL and fallback."""
    if _sync_lock.locked():
        return 0
    async with _sync_lock:
        return await _sync_events_locked(db, q=q, force=force)


async def _sync_events_locked(
    db: AsyncDatabase,
    q: Optional[str] = None,
    force: bool = False,
) -> int:
    col = db["events"]
    total = await col.count_documents({})

    if not force and not q and total > 0:
        latest = await col.find_one({}, sort=[("fetched_at", -1)])
        if latest and latest.get("fetched_at"):
            try:
                fetched_dt = datetime.fromisoformat(latest["fetched_at"])
                if datetime.now(timezone.utc) - fetched_dt < timedelta(
                    minutes=settings.sync_ttl_minutes
                ):
                    return 0
            except ValueError:
                pass

    raw_batch: list[dict[str, Any]] = []
    if q:
        raw_batch.extend(await newsflash_client.fetch_events(q=q, limit=15))
    else:
        highlights = await newsflash_client.fetch_highlights()
        fed_events = await newsflash_client.fetch_events(q="fed", limit=10)
        raw_batch.extend(highlights)
        raw_batch.extend(fed_events)

    inserted = 0
    if raw_batch:
        inserted = await upsert_events(db, raw_batch)

    # Ensure deterministic seed stories exist if DB is still empty (offline or 429)
    if await col.count_documents({}) == 0:
        inserted += await upsert_events(db, SEED_EVENTS)

    await enrich_event_images(db, limit=20)
    return inserted


async def enrich_event_images(db: AsyncDatabase, limit: int = 20) -> int:
    """Concurrently extract and cache original publisher images and full article text."""
    col = db["events"]
    unchecked = (
        await col.find(
            {
                "$or": [
                    {"image_checked_at": {"$exists": False}},
                    {"full_text_checked_at": {"$exists": False}},
                ]
            }
        )
        .sort([("published_at", -1)])
        .limit(limit)
        .to_list(length=limit)
    )
    if not unchecked:
        return 0

    sem = asyncio.Semaphore(6)
    now_iso = datetime.now(timezone.utc).isoformat()

    async def _process_one(doc: dict[str, Any]) -> bool:
        async with sem:
            ext_id = str(doc.get("external_id") or "")
            article_url = str(doc.get("url") or "").strip()
            if not article_url:
                for art in doc.get("articles") or []:
                    if isinstance(art, dict) and art.get("url"):
                        article_url = str(art["url"]).strip()
                        break

            # If still missing URL on a NewsFlash event, lazily inspect event detail
            if not article_url and ext_id and not ext_id.startswith("seed-"):
                detail = await newsflash_client.fetch_event_detail(ext_id)
                if detail:
                    norm = newsflash_client.normalize_newsflash_event(detail)
                    article_url = norm.get("url") or ""

            result: dict[str, Optional[str]] = {
                "image_url": None,
                "image_attribution": None,
                "full_text": None,
            }
            if article_url:
                result = await image_extractor.extract_article_metadata(
                    article_url,
                    db=db,
                    fallback_source=doc.get("source_name"),
                )

            update_fields: dict[str, Any] = {
                "image_url": result.get("image_url"),
                "image_attribution": result.get("image_attribution"),
                "image_checked_at": now_iso,
                "full_text_checked_at": now_iso,
            }
            if article_url and not doc.get("url"):
                update_fields["url"] = article_url

            # Store retrieved full article text; only re-analyze in fast mock mode to avoid double GPU runs
            full_text = result.get("full_text")
            if full_text and len(full_text) > len(str(doc.get("summary") or "")):
                update_fields["full_text"] = full_text
                if settings.use_fake_models:
                    re_analyzed = await asyncio.to_thread(
                        analyzer.analyze_story,
                        title=str(doc.get("title") or ""),
                        text=full_text,
                        corroboration=int(doc.get("corroboration", 1)),
                        articles=doc.get("articles") or [],
                        url=article_url,
                        source="feed",
                    )
                    update_fields["nutshell"] = re_analyzed["nutshell"]
                    update_fields["truth_score"] = re_analyzed["truth_score"]
                    update_fields["is_propaganda"] = re_analyzed["is_propaganda"]
                    update_fields["flagged_excerpts"] = re_analyzed["flagged_excerpts"]
                    update_fields["claims"] = re_analyzed["claims"]

            await col.update_one({"_id": doc["_id"]}, {"$set": update_fields})
            return bool(result.get("image_url") or full_text)

    results = await asyncio.gather(
        *[_process_one(d) for d in unchecked], return_exceptions=True
    )
    return sum(1 for r in results if r is True)


@router.get("/feed", response_model=FeedResponse)
async def get_feed(
    q: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    filter: Literal["all", "clean", "propaganda"] = Query(default="all"),
    limit: int = Query(default=25, ge=1, le=50),
):
    db = get_db()
    col = db["events"]

    # Ensure database has initial stories and purge any non-EN/AR cached entries
    await _purge_non_en_ar_events(db)
    if await col.count_documents({}) == 0:
        await sync_events_from_newsflash(db, force=True)
    else:
        await enrich_event_images(db, limit=15)

    # If user explicitly searches q (e.g., ?q=fed), query cache first and sync live if sparse
    query_filter: dict[str, Any] = {}
    if q and q.strip():
        q_clean = q.strip()
        query_filter["$or"] = [
            {"title": {"$regex": q_clean, "$options": "i"}},
            {"summary": {"$regex": q_clean, "$options": "i"}},
        ]
        cached_matches = await col.count_documents(query_filter)
        if cached_matches < 3:
            await sync_events_from_newsflash(db, q=q_clean, force=True)

    if category and category.strip():
        cat_key = category.strip().lower()
        mapped = TOPIC_CATEGORY_MAP.get(cat_key, [cat_key])
        query_filter["category"] = {"$in": mapped}

    if filter == "clean":
        query_filter["is_propaganda"] = False
    elif filter == "propaganda":
        query_filter["is_propaganda"] = True

    stories_docs = (
        await col.find(query_filter)
        .sort([("published_at", -1)])
        .limit(5)
        .to_list(length=5)
    )
    most_read_docs = (
        await col.find({})
        .sort([("reads_count", -1), ("published_at", -1)])
        .limit(3)
        .to_list(length=3)
    )
    daily_pic_docs = (
        await col.find(query_filter)
        .sort([("published_at", -1)])
        .limit(limit)
        .to_list(length=limit)
    )

    raw_categories = await col.distinct("category")
    available_categories = sorted(
        {str(c).strip().lower() for c in raw_categories if c and str(c).strip()}
    )

    return FeedResponse(
        stories=[_to_story_summary(d) for d in stories_docs],
        most_read=[_to_story_summary(d) for d in most_read_docs],
        daily_picture=[_to_story_summary(d) for d in daily_pic_docs],
        available_categories=available_categories,
        rate_limit_remaining=newsflash_client.get_rate_limit_remaining(),
    )


@router.post("/feed/sync")
async def trigger_sync(q: Optional[str] = Query(default="fed")):
    db = get_db()
    synced = await sync_events_from_newsflash(db, q=q, force=True)
    return {
        "synced": synced,
        "rate_limit_remaining": newsflash_client.get_rate_limit_remaining(),
    }


@router.get("/summary", response_model=SummaryResponse)
async def get_summary():
    db = get_db()
    col = db["events"]
    await _purge_non_en_ar_events(db)
    if await col.count_documents({}) == 0:
        await sync_events_from_newsflash(db, force=True)
    else:
        await enrich_event_images(db, limit=15)

    docs = await col.find({}).sort([("published_at", -1)]).limit(20).to_list(length=20)

    world_bullets = [
        d["nutshell"]
        for d in docs
        if d.get("category") in ("world", "politics", "policy")
    ][:2]
    trade_bullets = [
        d["nutshell"]
        for d in docs
        if d.get("category") in ("tradfi", "business", "trade", "markets")
    ][:2]
    energy_bullets = [
        d["nutshell"]
        for d in docs
        if d.get("category") in ("energy", "science", "tech", "health")
    ][:2]

    fallback_nutshells = [d["nutshell"] for d in docs[:3]]
    groups = [
        EssentialGroup(
            heading="WORLD & DIPLOMACY",
            bullets=world_bullets or fallback_nutshells[:1],
        ),
        EssentialGroup(
            heading="MARKETS & TRADE",
            bullets=trade_bullets or fallback_nutshells[1:2],
        ),
        EssentialGroup(
            heading="ENERGY & SCIENCE",
            bullets=energy_bullets or fallback_nutshells[2:3],
        ),
    ]

    now = datetime.now()
    date_label = f"{now.strftime('%A, %B')} {now.day}"
    daily_picture = [_to_story_summary(d) for d in docs]
    behind_claims = [_to_story_summary(d) for d in docs[:3]]

    return SummaryResponse(
        date_label=date_label,
        lead_category=docs[0].get("category", "world") if docs else "world",
        essential_story_groups=groups,
        daily_picture=daily_picture,
        behind_the_claims=behind_claims,
    )


@router.get("/stories/{story_id}", response_model=StoryDetail)
async def get_story_detail(story_id: str):
    db = get_db()
    col = db["events"]
    doc = await col.find_one({"external_id": story_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Story not found")

    await col.update_one({"external_id": story_id}, {"$inc": {"reads_count": 1}})
    doc["reads_count"] = int(doc.get("reads_count", 0)) + 1

    # Lazily fetch corroborating articles from Newsflash if missing (do not block or re-run GPU pipeline)
    if not doc.get("articles") and not story_id.startswith("seed-"):
        detail = await newsflash_client.fetch_event_detail(story_id)
        if detail and detail.get("articles"):
            norm = newsflash_client.normalize_newsflash_event(detail)
            doc["articles"] = norm["articles"]
            update_fields = {"articles": norm["articles"]}
            if not doc.get("claims"):
                re_analyzed = await asyncio.to_thread(
                    analyzer.analyze_story,
                    title=doc["title"],
                    text=doc["summary"],
                    corroboration=doc.get("corroboration", 1),
                    articles=norm["articles"],
                    url=doc.get("url") or "",
                    source="feed",
                )
                doc["claims"] = re_analyzed["claims"]
                update_fields["claims"] = re_analyzed["claims"]
            await col.update_one(
                {"external_id": story_id},
                {"$set": update_fields},
            )

    return _to_story_detail(doc)
