import logging
from app.database.base import Base, engine
from app.core.config import settings
from app.core.security import hash_password

logger = logging.getLogger("sentinelai.db")


def create_tables() -> None:
    """Create all database tables if they do not exist. Safe to call on every startup."""
    import app.models  # noqa: F401 - ensures all models are registered
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized")


def seed_default_settings(db) -> None:
    """Insert default settings if they do not exist."""
    from app.models.setting import Setting

    defaults = [
        ("confidence_threshold", str(settings.CONFIDENCE_THRESHOLD), "detection", "Minimum confidence for a valid detection"),
        ("iou_threshold", str(settings.IOU_THRESHOLD), "detection", "IoU threshold for NMS"),
        ("frame_skip", str(settings.FRAME_SKIP), "detection", "Process 1 of every N frames"),
        ("inference_width", str(settings.INFERENCE_WIDTH), "detection", "Frame width for inference (px)"),
        ("max_track_age", str(settings.MAX_TRACK_AGE), "tracking", "Frames before a track is dropped"),
        ("loitering_threshold", str(settings.LOITERING_THRESHOLD), "rules", "Seconds before loitering event triggers"),
        ("crowd_threshold", str(settings.CROWD_THRESHOLD), "rules", "Max persons before high-occupancy event"),
        ("event_cooldown", str(settings.EVENT_COOLDOWN), "rules", "Seconds between duplicate events for same track"),
        ("abandoned_threshold", str(settings.ABANDONED_THRESHOLD), "rules", "Seconds before abandoned object event (experimental)"),
        ("snapshot_enabled", str(settings.SNAPSHOT_ENABLED).lower(), "evidence", "Capture evidence screenshots on events"),
        ("clip_enabled", str(settings.CLIP_ENABLED).lower(), "evidence", "Record short video clips on events"),
        ("evidence_retention_days", str(settings.EVIDENCE_RETENTION_DAYS), "evidence", "Days to retain evidence files"),
        ("log_level", settings.LOG_LEVEL, "system", "Application log level"),
    ]

    for key, value, category, desc in defaults:
        if not db.query(Setting).filter(Setting.key == key).first():
            db.add(Setting(key=key, value=value, category=category, description=desc))
    db.commit()
    logger.info("Default settings seeded")


def ensure_admin_exists(db) -> None:
    """Create the default admin account if no users exist."""
    from app.models.user import User

    if db.query(User).count() == 0:
        admin = User(
            username="admin",
            email="admin@sentinelai.local",
            hashed_password=hash_password("admin123"),
            full_name="System Administrator",
            role="admin",
            is_active=True,
        )
        db.add(admin)
        db.commit()
        logger.info("Default admin user created (username=admin)")
        logger.warning("SECURITY: Change the default password before production deployment!")


def init_db(db) -> None:
    """Full database initialization: tables + default data."""
    create_tables()
    seed_default_settings(db)
    ensure_admin_exists(db)
