import logging
from typing import Optional
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload
from sqlalchemy import desc

from app.core.security import get_current_user
from app.database.base import get_db
from app.models.alert import Alert
from app.models.event import Event
from app.schemas.alert import AlertResponse, AlertAcknowledge, AlertFeedback
import logging
from app.services.feedback_dataset import record_feedback

logger = logging.getLogger("sentinelai.api.alerts")
router = APIRouter(prefix="/alerts", tags=["Alerts"])


@router.get("")
def list_alerts(
    status: Optional[str] = None,
    severity: Optional[str] = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    _=Depends(get_current_user),
):
    q = db.query(Alert).options(joinedload(Alert.event).joinedload(Event.camera))
    if status:
        q = q.filter(Alert.status == status)
    if severity:
        q = q.filter(Alert.severity == severity)
    total = q.count()
    alerts = q.order_by(desc(Alert.created_at)).offset((page - 1) * page_size).limit(page_size).all()

    items = []
    for a in alerts:
        item = AlertResponse.model_validate(a)
        if a.event:
            item.event_type = a.event.event_type
            item.evidence_path = a.event.evidence_path
            item.feedback = _event_feedback(a.event)
            if a.event.camera:
                item.camera_name = a.event.camera.name
                item.camera_identifier = a.event.camera.camera_id
        items.append(item.model_dump())

    return {"items": items, "total": total, "page": page, "page_size": page_size, "pages": (total + page_size - 1) // page_size}


@router.get("/unread-count")
def get_unread_count(db: Session = Depends(get_db), _=Depends(get_current_user)):
    return {"count": db.query(Alert).filter(Alert.status == "NEW").count()}


@router.patch("/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: int, data: AlertAcknowledge, db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    alert.status = "ACKNOWLEDGED"
    alert.acknowledged_by = data.acknowledged_by or current_user.username
    alert.acknowledged_at = datetime.now(timezone.utc)
    db.commit()
    return {"message": "Alert acknowledged"}


@router.patch("/{alert_id}/feedback")
def submit_alert_feedback(
    alert_id: int,
    data: AlertFeedback,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    alert = (
        db.query(Alert)
        .options(joinedload(Alert.event))
        .filter(Alert.id == alert_id)
        .first()
    )
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    if not alert.event or alert.event.event_type not in {
        "FIRE", "SMOKE", "SCREEN_FIRE_SUSPECTED",
    }:
        raise HTTPException(
            status_code=400,
            detail="Feedback is only available for fire and smoke alerts",
        )

    extra_data = (
        dict(alert.event.extra_data)
        if isinstance(alert.event.extra_data, dict)
        else {}
    )
    extra_data["human_feedback"] = {
        "label": data.label,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "username": current_user.username,
        "note": (data.note or "").strip() or None,
    }
    alert.event.extra_data = extra_data
    if alert.status == "NEW":
        # Answering the alert counts as acknowledging it
        alert.status = "ACKNOWLEDGED"
        alert.acknowledged_by = current_user.username
        alert.acknowledged_at = datetime.now(timezone.utc)
    db.commit()
    dataset_saved = False
    try:
        camera = getattr(alert.event, "camera", None)
        record = record_feedback(
            event_id=alert.event.id,
            event_type=alert.event.event_type,
            camera_id=getattr(camera, "camera_id", None) or str(alert.event.camera_id),
            extra_data=extra_data,
            answer=data.label,
            note=data.note,
            username=current_user.username,
            event_time=alert.event.timestamp,
        )
        dataset_saved = record is not None
    except Exception as exc:
        logging.getLogger("sentinelai.alerts").warning("Could not write training sample: %s", exc)
    return {"message": "Feedback saved", "feedback": data.label, "dataset_saved": dataset_saved}


@router.patch("/{alert_id}/resolve")
def resolve_alert(alert_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    alert.status = "RESOLVED"
    alert.resolved_at = datetime.now(timezone.utc)
    db.commit()
    return {"message": "Alert resolved"}


@router.get("/{alert_id}", response_model=AlertResponse)
def get_alert(alert_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    alert = db.query(Alert).options(joinedload(Alert.event).joinedload(Event.camera)).filter(Alert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    item = AlertResponse.model_validate(alert)
    if alert.event:
        item.event_type = alert.event.event_type
        item.evidence_path = alert.event.evidence_path
        item.feedback = _event_feedback(alert.event)
        if alert.event.camera:
            item.camera_name = alert.event.camera.name
            item.camera_identifier = alert.event.camera.camera_id
    return item


def _event_feedback(event: Event) -> Optional[str]:
    if not isinstance(event.extra_data, dict):
        return None
    feedback = event.extra_data.get("human_feedback")
    if not isinstance(feedback, dict):
        return None
    label = feedback.get("label")
    return label if label in {"correct", "false_alarm"} else None
