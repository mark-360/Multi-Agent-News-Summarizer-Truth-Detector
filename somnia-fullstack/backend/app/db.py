from typing import Optional
from pymongo import AsyncMongoClient, ASCENDING, DESCENDING, TEXT
from pymongo.asynchronous.database import AsyncDatabase

from .config import settings

_client: Optional[AsyncMongoClient] = None
_db: Optional[AsyncDatabase] = None


async def connect_db() -> AsyncDatabase:
    """Initialize AsyncMongoClient singleton and ensure indexes."""
    global _client, _db
    if _client is None:
        _client = AsyncMongoClient(
            settings.mongo_uri,
            serverSelectionTimeoutMS=5000,
        )
        _db = _client[settings.mongo_db]
    await ensure_indexes(_db)
    return _db


async def close_db() -> None:
    """Close AsyncMongoClient cleanly on shutdown."""
    global _client, _db
    if _client is not None:
        await _client.close()
        _client = None
        _db = None


def get_db() -> AsyncDatabase:
    if _db is None:
        raise RuntimeError("Database not initialized. Call connect_db() in lifespan.")
    return _db


async def ping_db() -> bool:
    try:
        db = get_db()
        await db.command("ping")
        return True
    except Exception:
        return False


async def ensure_indexes(db: AsyncDatabase) -> None:
    """Create required indexes across events, url_checks, sources, and fishing_stats."""
    events = db["events"]
    await events.create_index([("external_id", ASCENDING)], unique=True)
    await events.create_index([("is_propaganda", ASCENDING), ("published_at", DESCENDING)])
    await events.create_index([("title", TEXT)])
    await events.create_index([("category", ASCENDING)])

    url_checks = db["url_checks"]
    await url_checks.create_index([("id", ASCENDING)], unique=True)
    await url_checks.create_index([("created_at", DESCENDING)])

    sources = db["sources"]
    await sources.create_index([("slug", ASCENDING)], unique=True)

    fishing_stats = db["fishing_stats"]
    await fishing_stats.create_index([("client_id", ASCENDING)], unique=True)

    feedback = db["feedback"]
    await feedback.create_index([("created_at", DESCENDING)])
    await feedback.create_index([("exported_for_retrain", ASCENDING)])
