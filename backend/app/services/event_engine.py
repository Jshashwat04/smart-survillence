"""
Centralized Event Engine — the single place where surveillance events are created.

All event creation MUST go through this module. Never scatter event creation
across random files. The pipeline:

    Raw detection data
    ↓
    Validate & enrich
    ↓
    Write Event to DB
    ↓
    Create associated Alert
    ↓
    Broadcast via WebSocket
    ↓
    Return event ID
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from app.database.base import SessionLocal
from app.models.event import Event
from app.models.alert import Alert
from app.models.camera import Camera
from app.models.system_log import SystemLog
from app.services.websocket_manager import ws_manager

logger = logging.getLogger("sentinelai.event_engine")


# Maps event_type → (default severity, alert title template)
EVENT_CONFIG: Dict[str, Dict[str, str]] = {
    "INTRUSION": {
        "severity": "CRITICAL",
        "title": "Zone Entry Detected",
        "icon": "🚨",
    },
    "LOITERING": {
        "severity": "HIGH",
        "title": "Prolonged Presence Detected",
        "icon": "⏱️",
    },
    "HIGH_OCCUPANCY": {
        "severity": "MEDIUM",
        "title": "High Occupancy Detected",
        "icon": "👥",
    },
    "ABANDONED_OBJECT": {
        "severity": "MEDIUM",
        "title": "Unattended Object Detected",
        "icon": "🎒",
    },
    "FIRE": {
        "severity": "CRITICAL",
        "title": "Fire Detected",
        "icon": "🔥",
    },
    "SCREEN_FIRE_SUSPECTED": {
        "severity": "MEDIUM",
        "title": "Possible On-Screen Fire",
        "icon": "⚠️",
    },
    "SMOKE": {
        "severity": "HIGH",
        "title": "Smoke Detected",
        "icon": "💨",
    },
    "GUARD_PERSON": {
        "severity": "CRITICAL",
        "title": "Person Detected in Guard Mode",
        "icon": "🕵️",
    },
    "CAMERA_TAMPER": {
        "severity": "CRITICAL",
        "title": "Camera Tampering",
        "icon": "📷",
    },
    "GUARD_MOTION": {
        "severity": "HIGH",
        "title": "Movement Detected in Guard Mode",
        "icon": "👀",
    },
    "OBJECT_DETECTION": {
        "severity": "LOW",
        "title": "Object Detected",
        "icon": "👁️",
    },
    "SYSTEM_WARNING": {
        "severity": "MEDIUM",
        "title": "System Warning",
        "icon": "⚠️",
    },
    "CAMERA_OFFLINE": {
        "severity": "HIGH",
        "title": "Camera Offline",
        "icon": "📷",
    },
}

# Severity to numeric ordering (higher = more severe)
SEVERITY_ORDER = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


async def create_event(event_data: Dict[str, Any]) -> Optional[int]:
    """
    Create an event (and associated alert) from pipeline data.

    This is the central entry point for all event creation.
    Handles DB writes and WebSocket broadcasts.

    Returns the created event's database ID, or None on failure.
    """
    event_type = event_data.get("event_type", "OBJECT_DETECTION")

    # Handle camera status notifications (not a real event)
    if event_type == "CAMERA_STATUS":
        await _handle_camera_status(event_data)
        return None

    db = SessionLocal()
    try:
        config = EVENT_CONFIG.get(event_type, EVENT_CONFIG["OBJECT_DETECTION"])
        severity = event_data.get("severity") or config["severity"]

        # Create the Event record
        event = Event(
            camera_id=event_data.get("camera_db_id"),
            zone_id=event_data.get("zone_id"),
            event_type=event_type,
            severity=severity,
            timestamp=datetime.now(timezone.utc),
            confidence=event_data.get("confidence"),
            description=event_data.get("description", config["title"]),
            track_id=event_data.get("track_id"),
            evidence_path=event_data.get("evidence_path"),
            clip_path=event_data.get("clip_path"),
            status="active",
            extra_data=event_data.get("extra_data", {}),
        )
        db.add(event)
        db.flush()  # get event.id without committing

        # Create associated Alert
        camera_id_str = event_data.get("camera_id", f"CAM-{event.camera_id}")
        zone_name = event_data.get("zone_name", "")
        title = config["title"]
        desc_parts = [f"Camera: {camera_id_str}"]
        if zone_name:
            desc_parts.append(f"Zone: {zone_name}")
        if event_data.get("track_id") is not None:
            desc_parts.append(f"Track ID: {event_data['track_id']}")
        if event_data.get("confidence"):
            desc_parts.append(f"Confidence: {event_data['confidence']:.0%}")

        alert = Alert(
            event_id=event.id,
            severity=severity,
            status="NEW",
            title=title,
            description=" | ".join(desc_parts),
        )
        db.add(alert)

        # Log to system logs
        log_entry = SystemLog(
            level="WARNING" if SEVERITY_ORDER.get(severity, 1) >= 3 else "INFO",
            source="event_engine",
            message=f"{event_type}: {event.description}",
            details=str(event_data.get("extra_data", {})),
        )
        db.add(log_entry)

        db.commit()
        db.refresh(event)
        db.refresh(alert)

        logger.info(
            f"Event created: {event_type} [{severity}] "
            f"camera={camera_id_str} id={event.id}"
        )

        # Broadcast via WebSocket
        ws_payload = {
            "type": "new_event",
            "event": {
                "id": event.id,
                "event_type": event_type,
                "severity": severity,
                "description": event.description,
                "camera_id": camera_id_str,
                "zone_name": zone_name,
                "track_id": event_data.get("track_id"),
                "confidence": event_data.get("confidence"),
                "timestamp": event.timestamp.isoformat(),
                "evidence_path": event.evidence_path,
            },
            "alert": {
                "id": alert.id,
                "title": alert.title,
                "description": alert.description,
                "severity": alert.severity,
                "status": alert.status,
                "created_at": alert.created_at.isoformat() if alert.created_at else None,
            },
        }
        await ws_manager.broadcast("events", ws_payload)
        await ws_manager.broadcast("alerts", {**ws_payload, "type": "new_alert"})
        await ws_manager.broadcast("dashboard", {"type": "kpi_update"})

        return event.id

    except Exception as e:
        logger.error(f"Failed to create event: {e}", exc_info=True)
        db.rollback()
        return None
    finally:
        db.close()


async def create_system_event(
    event_type: str,
    description: str,
    severity: str = "MEDIUM",
    camera_id: Optional[int] = None,
) -> Optional[int]:
    """Convenience function for system-level events (camera offline, etc.)."""
    return await create_event({
        "camera_db_id": camera_id,
        "event_type": event_type,
        "severity": severity,
        "description": description,
        "camera_id": f"CAM-{camera_id}" if camera_id else "SYSTEM",
    })


async def _handle_camera_status(event_data: Dict[str, Any]) -> None:
    """Update camera status in DB and broadcast status change."""
    db = SessionLocal()
    try:
        camera = db.query(Camera).filter(
            Camera.id == event_data.get("camera_db_id")
        ).first()
        if camera:
            camera.status = event_data.get("status", "unknown")
            db.commit()

        await ws_manager.broadcast("dashboard", {
            "type": "camera_status",
            "camera_db_id": event_data.get("camera_db_id"),
            "camera_id": event_data.get("camera_id"),
            "status": event_data.get("status"),
        })
    except Exception as e:
        logger.error(f"Failed to update camera status: {e}")
    finally:
        db.close()
