"""
SentinelAI — FastAPI Application Entry Point

Startup sequence:
  1. Configure logging
  2. Initialize database (tables + seed defaults)
  3. Initialize AI pipeline manager
  4. Mount API routers
  5. Configure CORS
  6. Serve static evidence files
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.logging_config import setup_logging
from app.database.base import SessionLocal
from app.database.init_db import init_db
from app.ai.pipeline.pipeline_manager import pipeline_manager
from app.services.event_engine import create_event

# Configure logging first
setup_logging()
logger = logging.getLogger("sentinelai.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown logic."""
    # ── Startup ────────────────────────────────────────────────────────────────
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    # Initialize database
    db = SessionLocal()
    try:
        init_db(db)
    finally:
        db.close()

    # Ensure media directories exist
    settings.get_evidence_path()
    settings.get_upload_path()
    settings.resolve_path(settings.CLIPS_DIR).mkdir(parents=True, exist_ok=True)

    # Initialize AI pipeline manager
    loop = asyncio.get_event_loop()
    pipeline_manager.initialize(event_callback=create_event, loop=loop)
    logger.info(f"Pipeline manager ready. Model loaded: {pipeline_manager.model_loaded}")

    logger.info(f"{settings.APP_NAME} startup complete — API at http://localhost:8000/api/docs")
    yield

    # ── Shutdown ───────────────────────────────────────────────────────────────
    logger.info("Shutting down — stopping all pipelines...")
    pipeline_manager.stop_all()
    logger.info(f"{settings.APP_NAME} shutdown complete")


app = FastAPI(
    title=f"{settings.APP_NAME} API",
    version=settings.APP_VERSION,
    description="AI-powered Smart Surveillance System REST API",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

# ── CORS ───────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API Routers ────────────────────────────────────────────────────────────────
from app.api import auth, cameras, zones, events, alerts, analytics, system, surveillance, feedback, guard  # noqa: E402

app.include_router(auth.router, prefix="/api")
app.include_router(cameras.router, prefix="/api")
app.include_router(zones.router, prefix="/api")
app.include_router(events.router, prefix="/api")
app.include_router(alerts.router, prefix="/api")
app.include_router(analytics.router, prefix="/api")
app.include_router(system.router, prefix="/api")
app.include_router(surveillance.router, prefix="/api")
app.include_router(feedback.router, prefix="/api")
app.include_router(guard.router, prefix="/api")

# ── Static Files ───────────────────────────────────────────────────────────────
try:
    evidence_dir = settings.get_evidence_path()
    app.mount("/evidence", StaticFiles(directory=str(evidence_dir)), name="evidence")
    upload_dir = settings.get_upload_path()
    app.mount("/uploads", StaticFiles(directory=str(upload_dir)), name="uploads")
except Exception as e:
    logger.warning(f"Could not mount static directories: {e}")


@app.get("/")
def root():
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "operational",
        "docs": "/api/docs",
    }


@app.get("/api")
def api_root():
    return {
        "name": f"{settings.APP_NAME} API",
        "version": settings.APP_VERSION,
        "endpoints": [
            "/api/auth", "/api/cameras", "/api/zones", "/api/events",
            "/api/alerts", "/api/analytics", "/api/system", "/api/surveillance",
        ],
    }
