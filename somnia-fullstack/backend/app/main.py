"""SOMNIA FastAPI application entrypoint."""

import asyncio
import traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .db import close_db, connect_db, ping_db
from .metrics import metrics_response, prometheus_middleware
from .routers import check, events, fishing, mlops, sources


async def _background_sync(db):
    try:
        await events.sync_events_from_newsflash(db, force=False)
    except Exception:
        traceback.print_exc()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db = await connect_db()
    if settings.use_fake_models:
        try:
            await events.sync_events_from_newsflash(db, force=False)
        except Exception:
            pass
    else:
        # Don't block server startup while real models analyze initial feed stories
        asyncio.create_task(_background_sync(db))
    yield
    await close_db()


app = FastAPI(
    title="SOMNIA API",
    version="1.0.0",
    lifespan=lifespan,
)

app.middleware("http")(prometheus_middleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials="*" not in settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(events.router)
app.include_router(check.router)
app.include_router(sources.router)
app.include_router(fishing.router)
app.include_router(mlops.router)


@app.get("/api/health")
async def health():
    db_ok = await ping_db()
    return {
        "ok": True,
        "db": "connected" if db_ok else "disconnected",
        "mode": "mock" if settings.use_fake_models else "real_ml",
    }


@app.get("/metrics")
async def metrics():
    return metrics_response()
