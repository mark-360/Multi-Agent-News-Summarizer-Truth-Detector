"""Truth Check URL submission and history routes."""

import asyncio
from datetime import datetime, timezone
import uuid
from fastapi import APIRouter, HTTPException, Query

from ..db import get_db
from ..schemas import CheckUrlRequest, UrlCheckResponse
from ..services import analyzer, image_extractor, url_fetcher

router = APIRouter(prefix="/api", tags=["check"])


def _to_check_response(doc: dict) -> UrlCheckResponse:
    return UrlCheckResponse(
        id=str(doc["id"]),
        url=str(doc["url"]),
        domain=str(doc["domain"]),
        category=str(doc.get("category") or "general"),
        title=str(doc["title"]),
        nutshell=str(doc["nutshell"]),
        summary=str(doc.get("summary") or doc["nutshell"]),
        truth_score=int(doc["truth_score"]),
        is_propaganda=bool(doc["is_propaganda"]),
        flagged_excerpts=doc.get("flagged_excerpts") or [],
        claims=doc.get("claims") or [],
        created_at=str(doc["created_at"]),
        image_url=doc.get("image_url"),
        image_attribution=doc.get("image_attribution"),
    )


@router.post("/check-url", response_model=UrlCheckResponse)
async def check_url(payload: CheckUrlRequest):
    try:
        normalized = url_fetcher.normalize_url(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    db = get_db()
    cached = await db["url_checks"].find_one({"url": normalized}, sort=[("created_at", -1)])
    if cached:
        return _to_check_response(cached)

    try:
        extracted = await url_fetcher.fetch_article_from_url(normalized)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    analysis = await asyncio.to_thread(
        analyzer.analyze_story,
        title=extracted["title"],
        text=extracted["text"],
        corroboration=1,
        articles=[
            {
                "source": extracted["domain"],
                "title": extracted["title"],
                "url": extracted["url"],
            }
        ],
        url=extracted["url"],
        source="url",
    )

    img_info = await image_extractor.get_article_image(
        extracted["url"], db=db, fallback_source=extracted["domain"]
    )

    check_doc = {
        "id": uuid.uuid4().hex[:12],
        "url": extracted["url"],
        "domain": extracted["domain"],
        "category": extracted["category"],
        "title": extracted["title"],
        "nutshell": analysis["nutshell"],
        "summary": extracted["text"][:900],
        "truth_score": analysis["truth_score"],
        "is_propaganda": analysis["is_propaganda"],
        "flagged_excerpts": analysis["flagged_excerpts"],
        "claims": analysis["claims"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "image_url": img_info.get("image_url"),
        "image_attribution": img_info.get("image_attribution"),
    }

    await db["url_checks"].insert_one(check_doc)
    return _to_check_response(check_doc)


@router.get("/checks", response_model=list[UrlCheckResponse])
async def list_checks(limit: int = Query(default=10, ge=1, le=30)):
    db = get_db()
    docs = (
        await db["url_checks"]
        .find({})
        .sort([("created_at", -1)])
        .limit(limit)
        .to_list(length=limit)
    )
    return [_to_check_response(d) for d in docs]


@router.get("/checks/{check_id}", response_model=UrlCheckResponse)
async def get_check_detail(check_id: str):
    db = get_db()
    doc = await db["url_checks"].find_one({"id": check_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Check not found")
    return _to_check_response(doc)
