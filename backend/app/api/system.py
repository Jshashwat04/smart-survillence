import logging
import platform
import time
from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc, text

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

from app.core.security import get_current_user
from app.database.base import get_db, engine
from app.models.setting import Setting
from app.models.system_log import SystemLog
from app.models.camera import Camera
from app.ai.pipeline.pipeline_manager import pipeline_manager
from app.core.config import settings as app_settings

logger = logging.getLogger("sentinelai.api.system")
router = APIRouter(prefix="/system", tags=["System"])
APP_START_TIME = time.time()


@router.get("/health")
def system_health(db: Session = Depends(get_db), _=Depends(get_current_user)):
    cameras = db.query(Camera).all()
    camera_statuses = []
    for cam in cameras:
        live = pipeline_manager.get_status(cam.id)
        camera_statuses.append({
            "id": cam.id, "camera_id": cam.camera_id, "name": cam.name,
            "status": "online" if (live and live["is_running"]) else cam.status,
            "fps": live["fps"] if live else 0,
            "capture_fps": live["capture_fps"] if live else 0,
            "inference_fps": live["inference_fps"] if live else 0,
            "inference_ms": live["inference_ms"] if live else 0,
        })

    cpu_percent = None
    memory_info = None
    if PSUTIL_AVAILABLE:
        try:
            cpu_percent = psutil.cpu_percent(interval=0.1)
            mem = psutil.virtual_memory()
            memory_info = {"total_gb": round(mem.total / 1024**3, 1), "used_gb": round(mem.used / 1024**3, 1), "percent": mem.percent}
        except Exception:
            pass

    return {
        "status": "healthy",
        "app_name": app_settings.APP_NAME,
        "version": app_settings.APP_VERSION,
        "uptime_seconds": int(time.time() - APP_START_TIME),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "database": {"status": "ok"},
        "ai_model": {
            "loaded": pipeline_manager.model_loaded,
            "path": app_settings.MODEL_PATH,
            "error": pipeline_manager.model_error,
            "avg_inference_ms": round(pipeline_manager.avg_inference_ms, 1),
        },
        "fire_model": {
            "enabled": app_settings.FIRE_DETECTION_ENABLED,
            "loaded": pipeline_manager.fire_model_loaded,
            "path": app_settings.FIRE_MODEL_PATH,
            "error": None if pipeline_manager.fire_model_loaded else pipeline_manager.fire_model_error,
        },
        "screen_model": {
            "enabled": app_settings.SCREEN_MODEL_ENABLED,
            "loaded": pipeline_manager.screen_model_loaded,
            "path": app_settings.SCREEN_MODEL_PATH,
            "error": None if pipeline_manager.screen_model_loaded else pipeline_manager.screen_model_error,
        },
        "pose_model": {
            "enabled": app_settings.POSE_ENABLED,
            "loaded": pipeline_manager.pose_model_loaded,
            "path": app_settings.POSE_MODEL_PATH,
            "error": None if pipeline_manager.pose_model_loaded else pipeline_manager.pose_model_error,
        },
        "active_pipelines": pipeline_manager.active_camera_count,
        "cameras": camera_statuses,
        "system": {
            "cpu_percent": cpu_percent,
            "memory": memory_info,
            "platform": platform.system(),
            "python_version": platform.python_version(),
        },
    }


@router.get("/settings")
def get_settings(category: Optional[str] = None, db: Session = Depends(get_db), _=Depends(get_current_user)):
    q = db.query(Setting)
    if category:
        q = q.filter(Setting.category == category)
    return [{"id": s.id, "key": s.key, "value": s.value, "category": s.category, "description": s.description} for s in q.all()]


@router.put("/settings/{key}")
def update_setting(key: str, body: dict, db: Session = Depends(get_db), _=Depends(get_current_user)):
    setting = db.query(Setting).filter(Setting.key == key).first()
    if not setting:
        setting = Setting(key=key, value=str(body.get("value", "")), category=body.get("category", "general"))
        db.add(setting)
    else:
        setting.value = str(body.get("value", setting.value))
    db.commit()
    return {"message": "Setting updated", "key": key, "value": setting.value}


@router.get("/logs")
def get_logs(level: Optional[str] = None, limit: int = Query(default=50, ge=1, le=500), db: Session = Depends(get_db), _=Depends(get_current_user)):
    q = db.query(SystemLog)
    if level:
        q = q.filter(SystemLog.level == level.upper())
    logs = q.order_by(desc(SystemLog.timestamp)).limit(limit).all()
    return [{"id": l.id, "level": l.level, "source": l.source, "message": l.message, "timestamp": l.timestamp.isoformat() if l.timestamp else None} for l in logs]
