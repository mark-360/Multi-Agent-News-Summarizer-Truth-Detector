"""Go Fishing mini-game routes with server-side verdict checking and MongoDB persistence."""

from datetime import datetime, timezone
import random
from typing import Literal, Optional
from fastapi import APIRouter, HTTPException, Query

from ..db import get_db
from ..schemas import (
    FishingCatchEntry,
    FishingGuessRequest,
    FishingGuessResponse,
    FishingStatsResponse,
    FishingStoryRedacted,
)
from ..services.fake_models import make_non_spoiling_nutshell
from .events import _purge_non_en_ar_events, sync_events_from_newsflash

router = APIRouter(prefix="/api/fishing", tags=["fishing"])


def _fish_for_story(is_propaganda: bool, truth_score: int) -> Literal["blue", "coral", "mint"]:
    if is_propaganda:
        return "coral"
    if truth_score >= 88:
        return "mint"
    return "blue"


async def _get_or_create_stats(client_id: str) -> dict:
    db = get_db()
    col = db["fishing_stats"]
    doc = await col.find_one({"client_id": client_id})
    if not doc:
        doc = {
            "client_id": client_id,
            "streak": 0,
            "caught_count": 0,
            "correct_count": 0,
            "catch_log": [],
        }
        await col.insert_one(doc)
    return doc


@router.get("/random", response_model=FishingStoryRedacted)
async def get_random_fishing_story(exclude: Optional[str] = Query(default=None)):
    db = get_db()
    col = db["events"]
    await _purge_non_en_ar_events(db)
    if await col.count_documents({}) == 0:
        await sync_events_from_newsflash(db, force=True)

    excluded_ids = [x.strip() for x in (exclude or "").split(",") if x.strip()]
    query = {"external_id": {"$nin": excluded_ids}} if excluded_ids else {}
    candidates = await col.find(query).limit(30).to_list(length=30)
    if not candidates:
        candidates = await col.find({}).limit(30).to_list(length=30)
    if not candidates:
        raise HTTPException(status_code=404, detail="No stories available right now")

    chosen = random.choice(candidates)
    return FishingStoryRedacted(
        id=str(chosen["external_id"]),
        title=str(chosen["title"]),
        nutshell=make_non_spoiling_nutshell(
            str(chosen["title"]),
            str(chosen.get("summary") or chosen.get("nutshell") or ""),
        ),
        category=str(chosen.get("category") or "world"),
    )


@router.post("/guess", response_model=FishingGuessResponse)
async def submit_fishing_guess(payload: FishingGuessRequest):
    db = get_db()
    story = await db["events"].find_one({"external_id": payload.story_id})
    if not story:
        raise HTTPException(status_code=404, detail="Story not found")

    actual_propaganda = bool(story.get("is_propaganda", False))
    truth_score = int(story.get("truth_score", 80))
    correct = payload.guess_propaganda == actual_propaganda
    fish_type = _fish_for_story(actual_propaganda, truth_score)

    stats_doc = await _get_or_create_stats(payload.client_id)
    new_streak = int(stats_doc.get("streak", 0)) + 1 if correct else 0
    new_caught = int(stats_doc.get("caught_count", 0)) + 1
    new_correct = int(stats_doc.get("correct_count", 0)) + (1 if correct else 0)

    catch_entry = {
        "story_id": str(story["external_id"]),
        "title": str(story["title"]),
        "truth_score": truth_score,
        "is_propaganda": actual_propaganda,
        "fish_type": fish_type,
        "correct": correct,
        "caught_at": datetime.now(timezone.utc).isoformat(),
    }

    updated_log = [catch_entry] + (stats_doc.get("catch_log") or [])
    updated_log = updated_log[:10]

    await db["fishing_stats"].update_one(
        {"client_id": payload.client_id},
        {
            "$set": {
                "streak": new_streak,
                "caught_count": new_caught,
                "correct_count": new_correct,
                "catch_log": updated_log,
            }
        },
        upsert=True,
    )

    stats_response = FishingStatsResponse(
        client_id=payload.client_id,
        streak=new_streak,
        caught_count=new_caught,
        correct_count=new_correct,
        catch_log=[FishingCatchEntry(**item) for item in updated_log],
    )

    return FishingGuessResponse(
        correct=correct,
        truth_score=truth_score,
        is_propaganda=actual_propaganda,
        fish_type=fish_type,
        stats=stats_response,
    )


@router.get("/stats", response_model=FishingStatsResponse)
async def get_fishing_stats(client_id: str = Query(..., min_length=3)):
    doc = await _get_or_create_stats(client_id)
    return FishingStatsResponse(
        client_id=client_id,
        streak=int(doc.get("streak", 0)),
        caught_count=int(doc.get("caught_count", 0)),
        correct_count=int(doc.get("correct_count", 0)),
        catch_log=[FishingCatchEntry(**item) for item in (doc.get("catch_log") or [])],
    )
