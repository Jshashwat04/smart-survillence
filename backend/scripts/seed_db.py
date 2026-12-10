"""
Database seed script — populates demo data for the presentation.

Usage:
    cd backend
    python scripts/seed_db.py

This creates:
  - Admin user (admin / admin123)
  - 4 demo cameras
  - 5 surveillance zones
  - 50 historical events (last 7 days)
  - 15 sample alerts
"""

import sys
import os
import random
from datetime import datetime, timezone, timedelta

# Add backend root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import settings
from app.database.base import SessionLocal, engine
from app.database.init_db import create_tables, seed_default_settings
from app.core.security import hash_password
from app.models.user import User
from app.models.camera import Camera
from app.models.zone import Zone
from app.models.event import Event
from app.models.alert import Alert


def seed():
    create_tables()
    db = SessionLocal()

    try:
        # ── Users ──────────────────────────────────────────────────────────────
        if db.query(User).filter(User.username == "admin").first() is None:
            db.add(User(
                username="admin",
                email="admin@sentinelai.local",
                hashed_password=hash_password("admin123"),
                full_name="System Administrator",
                role="admin",
                is_active=True,
            ))

        if db.query(User).filter(User.username == "operator").first() is None:
            db.add(User(
                username="operator",
                email="operator@sentinelai.local",
                hashed_password=hash_password("operator123"),
                full_name="Security Operator",
                role="operator",
                is_active=True,
            ))
        db.commit()
        print("✓ Users seeded")

        # ── Cameras ────────────────────────────────────────────────────────────
        demo_cameras = [
            {
                "name": "Main Entrance",
                "camera_id": "CAM-01",
                "source": "media/demo_video.mp4",
                "source_type": "file",
                "location": "Building A - Main Gate",
                "description": "Primary entrance monitoring camera",
                "enabled": True,
            },
            {
                "name": "Parking Area",
                "camera_id": "CAM-02",
                "source": "media/demo_video.mp4",
                "source_type": "file",
                "location": "Parking Lot B",
                "description": "Parking lot surveillance",
                "enabled": True,
            },
            {
                "name": "Server Room",
                "camera_id": "CAM-03",
                "source": "media/demo_video.mp4",
                "source_type": "file",
                "location": "Building B - Floor 2",
                "description": "Restricted server room access monitoring",
                "enabled": True,
            },
            {
                "name": "Corridor West",
                "camera_id": "CAM-04",
                "source": "0",
                "source_type": "webcam",
                "location": "Building A - West Wing",
                "description": "West corridor webcam (live)",
                "enabled": True,
            },
        ]

        cam_objs = []
        for cam_data in demo_cameras:
            existing = db.query(Camera).filter(Camera.camera_id == cam_data["camera_id"]).first()
            if existing is None:
                cam = Camera(**cam_data)
                db.add(cam)
                db.flush()
                cam_objs.append(cam)
            else:
                cam_objs.append(existing)
        db.commit()
        print(f"✓ Cameras seeded ({len(cam_objs)} cameras)")

        # ── Zones ──────────────────────────────────────────────────────────────
        demo_zones = [
            {
                "camera_id": cam_objs[0].id,
                "name": "Main Gate Restricted",
                "zone_type": "rectangle",
                "coordinates": [
                    {"x": 0.55, "y": 0.1}, {"x": 0.95, "y": 0.1},
                    {"x": 0.95, "y": 0.9}, {"x": 0.55, "y": 0.9},
                ],
                "rules": ["intrusion", "loitering"],
                "color": "#ef4444",
                "enabled": True,
            },
            {
                "camera_id": cam_objs[2].id,
                "name": "Server Room Entry",
                "zone_type": "polygon",
                "coordinates": [
                    {"x": 0.3, "y": 0.2}, {"x": 0.8, "y": 0.2},
                    {"x": 0.8, "y": 0.8}, {"x": 0.3, "y": 0.8},
                ],
                "rules": ["intrusion"],
                "color": "#ef4444",
                "enabled": True,
            },
            {
                "camera_id": cam_objs[1].id,
                "name": "Parking Lot Monitor",
                "zone_type": "rectangle",
                "coordinates": [
                    {"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 0.0},
                    {"x": 1.0, "y": 1.0}, {"x": 0.0, "y": 1.0},
                ],
                "rules": ["crowd", "loitering"],
                "color": "#f59e0b",
                "enabled": True,
            },
        ]

        for zone_data in demo_zones:
            existing = db.query(Zone).filter(
                Zone.camera_id == zone_data["camera_id"],
                Zone.name == zone_data["name"]
            ).first()
            if existing is None:
                db.add(Zone(**zone_data))
        db.commit()
        print("✓ Zones seeded")

        # ── Historical Events ──────────────────────────────────────────────────
        event_templates = [
            ("INTRUSION", "CRITICAL", "Zone entry detected in 'Server Room Entry'", 0.94),
            ("INTRUSION", "CRITICAL", "Zone entry detected in 'Main Gate Restricted'", 0.91),
            ("LOITERING", "HIGH", "Prolonged presence detected (75s)", 0.88),
            ("LOITERING", "HIGH", "Prolonged presence detected in 'Main Gate Restricted' (120s)", 0.85),
            ("HIGH_OCCUPANCY", "MEDIUM", "High occupancy: 13 persons (threshold: 10)", 0.92),
            ("OBJECT_DETECTION", "LOW", "Person detected in monitored area", 0.89),
            ("CAMERA_OFFLINE", "HIGH", "Camera connection lost", None),
            ("ABANDONED_OBJECT", "MEDIUM", "[Experimental] Unattended backpack detected", 0.72),
        ]

        existing_count = db.query(Event).count()
        if existing_count < 10:
            now = datetime.now(timezone.utc)
            for i in range(50):
                days_ago = random.randint(0, 6)
                hours_ago = random.randint(0, 23)
                minutes_ago = random.randint(0, 59)
                ts = now - timedelta(days=days_ago, hours=hours_ago, minutes=minutes_ago)

                etype, severity, desc, conf = random.choice(event_templates)
                cam = random.choice(cam_objs)

                event = Event(
                    camera_id=cam.id,
                    event_type=etype,
                    severity=severity,
                    timestamp=ts,
                    confidence=conf,
                    description=desc,
                    track_id=random.randint(1, 50) if etype != "CAMERA_OFFLINE" else None,
                    status="active",
                    extra_data={"demo": True},
                )
                db.add(event)
                db.flush()

                # Create associated alert
                alert = Alert(
                    event_id=event.id,
                    severity=severity,
                    status=random.choice(["NEW", "ACKNOWLEDGED", "RESOLVED"]),
                    title=_get_alert_title(etype),
                    description=f"Camera: {cam.camera_id} | {desc}",
                )
                db.add(alert)

            db.commit()
            print("✓ Historical events and alerts seeded (50 events)")
        else:
            print(f"→ Events already exist ({existing_count}), skipping event seed")

        seed_default_settings(db)
        print("✓ Default settings seeded")
        print("\n🎉 Database seeded successfully!")
        print("   Login: admin / admin123")
        print("   Login: operator / operator123")

    except Exception as e:
        db.rollback()
        print(f"✗ Error: {e}")
        raise
    finally:
        db.close()


def _get_alert_title(event_type: str) -> str:
    titles = {
        "INTRUSION": "Zone Entry Detected",
        "LOITERING": "Prolonged Presence Detected",
        "HIGH_OCCUPANCY": "High Occupancy Detected",
        "OBJECT_DETECTION": "Object Detected",
        "CAMERA_OFFLINE": "Camera Offline",
        "ABANDONED_OBJECT": "Unattended Object Detected",
        "SYSTEM_WARNING": "System Warning",
    }
    return titles.get(event_type, "Security Event")


if __name__ == "__main__":
    seed()
