"""SOMNIA FastAPI application entrypoint."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .db import close_db, connect_db, ping_db
from .routers import check, events, fishing, sources


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db = await connect_db()
    try:
        await events.sync_events_from_newsflash(db, force=False)
    except Exception:
        # Never block server boot if upstream Newsflash is temporarily unreachable
        pass
    yield
    await close_db()


app = FastAPI(
    title="SOMNIA API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(events.router)
app.include_router(check.router)
app.include_router(sources.router)
app.include_router(fishing.router)


@app.get("/api/health")
async def health():
    db_ok = await ping_db()
    return {"ok": True, "db": "connected" if db_ok else "disconnected"}
