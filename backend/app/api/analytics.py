import logging
from datetime import datetime, timezone, timedelta
from typing import Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import func, desc, and_

from app.core.security import get_current_user
from app.database.base import get_db
from app.models.event import Event
from app.models.alert import Alert
from app.models.camera import Camera
from app.ai.pipeline.pipeline_manager import pipeline_manager

logger = logging.getLogger("sentinelai.api.analytics")
router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/summary")
def get_summary(db: Session = Depends(get_db), _=Depends(get_current_user)):
    """Dashboard KPI summary."""
    now = datetime.now(timezone.utc)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    total_cameras = db.query(Camera).count()
    active_cameras = max(
        db.query(Camera).filter(Camera.status == "online").count(),
        pipeline_manager.active_camera_count,
    )
    events_today = db.query(Event).filter(Event.timestamp >= today_start).count()
    active_alerts = db.query(Alert).filter(Alert.status == "NEW").count()
    critical_events = db.query(Event).filter(
        Event.severity == "CRITICAL", Event.timestamp >= today_start
    ).count()

    all_statuses = pipeline_manager.get_all_statuses()
    current_people = sum(s.get("current_person_count", 0) for s in all_statuses.values())

    return {
        "total_cameras": total_cameras,
        "active_cameras": active_cameras,
        "total_events": db.query(Event).count(),
        "events_today": events_today,
        "active_alerts": active_alerts,
        "critical_events_today": critical_events,
        "current_people_detected": current_people,
        "model_loaded": pipeline_manager.model_loaded,
        "avg_inference_ms": round(pipeline_manager.avg_inference_ms, 1),
    }


@router.get("/events-by-day")
def events_by_day(days: int = Query(default=7, ge=1, le=30), db: Session = Depends(get_db), _=Depends(get_current_user)):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = (
        db.query(func.date(Event.timestamp).label("date"), func.count(Event.id).label("count"))
        .filter(Event.timestamp >= since)
        .group_by(func.date(Event.timestamp))
        .order_by(func.date(Event.timestamp))
        .all()
    )
    return [{"date": str(r.date), "count": r.count} for r in rows]


@router.get("/events-by-type")
def events_by_type(days: int = Query(default=30, ge=1, le=90), db: Session = Depends(get_db), _=Depends(get_current_user)):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = (
        db.query(Event.event_type, func.count(Event.id).label("count"))
        .filter(Event.timestamp >= since)
        .group_by(Event.event_type)
        .order_by(desc("count"))
        .all()
    )
    return [{"event_type": r.event_type, "count": r.count} for r in rows]


@router.get("/events-by-severity")
def events_by_severity(days: int = Query(default=30, ge=1, le=90), db: Session = Depends(get_db), _=Depends(get_current_user)):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = (
        db.query(Event.severity, func.count(Event.id).label("count"))
        .filter(Event.timestamp >= since)
        .group_by(Event.severity)
        .all()
    )
    return [{"severity": r.severity, "count": r.count} for r in rows]


@router.get("/camera-activity")
def camera_activity(days: int = Query(default=7, ge=1, le=30), db: Session = Depends(get_db), _=Depends(get_current_user)):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = (
        db.query(Camera.camera_id, Camera.name, func.count(Event.id).label("event_count"))
        .outerjoin(Event, and_(Event.camera_id == Camera.id, Event.timestamp >= since))
        .group_by(Camera.id)
        .all()
    )
    return [{"camera_id": r.camera_id, "name": r.name, "event_count": r.event_count or 0} for r in rows]


@router.get("/hourly-distribution")
def hourly_distribution(days: int = Query(default=7, ge=1, le=30), db: Session = Depends(get_db), _=Depends(get_current_user)):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = (
        db.query(func.strftime("%H", Event.timestamp).label("hour"), func.count(Event.id).label("count"))
        .filter(Event.timestamp >= since)
        .group_by(func.strftime("%H", Event.timestamp))
        .order_by("hour")
        .all()
    )
    hour_map = {r.hour: r.count for r in rows}
    return [{"hour": f"{h:02d}:00", "count": hour_map.get(f"{h:02d}", 0)} for h in range(24)]


@router.get("/detection-stats")
def detection_stats(db: Session = Depends(get_db), _=Depends(get_current_user)):
    total = db.query(Event).count()
    from sqlalchemy import func as f
    from app.models.event import Event as E
    first = db.query(f.min(E.timestamp)).scalar()
    days_active = max(1, (datetime.now(timezone.utc) - first).days) if first else 1
    return {
        "total_events": total,
        "critical_events": db.query(Event).filter(Event.severity == "CRITICAL").count(),
        "intrusion_events": db.query(Event).filter(Event.event_type == "INTRUSION").count(),
        "loitering_events": db.query(Event).filter(Event.event_type == "LOITERING").count(),
        "high_occupancy_events": db.query(Event).filter(Event.event_type == "HIGH_OCCUPANCY").count(),
        "avg_events_per_day": round(total / days_active, 1),
        "days_active": days_active,
    }
