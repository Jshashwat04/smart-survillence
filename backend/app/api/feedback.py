import base64
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import List, Literal, Optional

import cv2
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.ai.pipeline.pipeline_manager import pipeline_manager
from app.core.security import get_current_user
from app.database.base import get_db
from app.models.camera import Camera
from app.models.event import Event
from app.services import feedback_dataset

logger = logging.getLogger("sentinelai.api.feedback")
router = APIRouter(prefix="/feedback", tags=["Feedback"])


class MissedFireCapture(BaseModel):
    camera_id: int


class MissedBox(BaseModel):
    kind: Literal["fire", "smoke"]
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)


class MissedFireSave(BaseModel):
    camera_id: int
    boxes: List[MissedBox] = Field(min_length=1, max_length=20)
    note: Optional[str] = Field(default=None, max_length=500)


@router.post("/missed-fire/capture")
def capture_missed_fire_frame(
    data: MissedFireCapture,
    db: Session = Depends(get_db),
    _=Depends(get_current_user),
):
    """Freeze the camera's current frame so the operator can draw a box on the fire we missed."""
    camera = db.query(Camera).filter(Camera.id == data.camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    frame = pipeline_manager.get_raw_frame(data.camera_id)
    if frame is None:
        raise HTTPException(status_code=409, detail="Camera is not running. Start it first.")
    rel = feedback_dataset.save_raw_frame(frame, camera.camera_id, "missed_fire")
    if not rel:
        raise HTTPException(status_code=500, detail="Could not save the frame (is SAVE_RAW_FRAMES enabled?)")
    path = feedback_dataset.dataset_root() / rel
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    height, width = frame.shape[:2]
    return {
        "sample": path.stem,
        "width": width,
        "height": height,
        "image": f"data:image/jpeg;base64,{encoded}",
    }


@router.post("/missed-fire/{sample}")
def save_missed_fire(
    sample: str,
    data: MissedFireSave,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    camera = db.query(Camera).filter(Camera.id == data.camera_id).first()
    meta = feedback_dataset.record_missed_fire(
        stem=sample,
        boxes=[
            {"class": box.kind, "xyxy_norm": [box.x1, box.y1, box.x2, box.y2]}
            for box in data.boxes
        ],
        note=data.note,
        username=current_user.username,
        camera_id=camera.camera_id if camera else str(data.camera_id),
    )
    if meta is None:
        raise HTTPException(status_code=400, detail="Could not save: unknown capture or boxes too small")
    return {"message": "Missed fire saved", "boxes": meta["box_count"]}


@router.delete("/missed-fire/{sample}")
def cancel_missed_fire(sample: str, _=Depends(get_current_user)):
    """Throw away a captured frame the operator decided not to submit."""
    return {"discarded": feedback_dataset.discard_pending_missed_fire(sample)}


# -- Detection-quality report for the dashboard ----------------------------------

FIRE_TYPES = ("FIRE", "SMOKE", "SCREEN_FIRE_SUSPECTED")
GUARD_TYPES = ("GUARD_PERSON", "GUARD_MOTION")
SAMPLE_TARGETS = (100, 500, 1000)


def _answer(event: Event) -> Optional[str]:
    extra = event.extra_data if isinstance(event.extra_data, dict) else {}
    feedback = extra.get("human_feedback")
    label = feedback.get("label") if isinstance(feedback, dict) else None
    return label if label in ("correct", "false_alarm") else None


def _local_date(moment: datetime):
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone().date()


def _dataset_counts() -> dict:
    counts = {"positive": 0, "negative": 0, "missed_fire": 0, "total": 0}
    meta_dir = feedback_dataset.dataset_root() / "meta"
    for path in meta_dir.glob("*.json"):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        counts["total"] += 1
        if meta.get("training_use") == "positive":
            counts["positive"] += 1
        else:
            counts["negative"] += 1
        if meta.get("event_type") == "MISSED_FIRE":
            counts["missed_fire"] += 1
    counts["next_target"] = next((t for t in SAMPLE_TARGETS if counts["total"] < t), SAMPLE_TARGETS[-1])
    return counts


@router.get("/summary")
def feedback_summary(
    days: int = Query(default=14, ge=1, le=60),
    db: Session = Depends(get_db),
    _=Depends(get_current_user),
):
    """How well the fire detection is doing, from the answers given on alerts."""
    events = db.query(Event).filter(Event.event_type.in_(FIRE_TYPES)).all()

    by_type = {kind: {"correct": 0, "false_alarm": 0, "unanswered": 0} for kind in FIRE_TYPES}
    today = datetime.now().date()
    daily = {
        today - timedelta(days=offset): {"confirmed": 0, "false_alarms": 0, "screen_warnings": 0, "unanswered": 0}
        for offset in range(days - 1, -1, -1)
    }
    for event in events:
        answer = _answer(event)
        by_type[event.event_type][answer or "unanswered"] += 1
        row = daily.get(_local_date(event.timestamp))
        if row is None:
            continue
        if event.event_type == "SCREEN_FIRE_SUSPECTED":
            row["screen_warnings"] += 1
        elif answer == "correct":
            row["confirmed"] += 1
        elif answer == "false_alarm":
            row["false_alarms"] += 1
        else:
            row["unanswered"] += 1

    real = [by_type["FIRE"], by_type["SMOKE"]]
    real_correct = sum(item["correct"] for item in real)
    real_false = sum(item["false_alarm"] for item in real)
    real_answered = real_correct + real_false
    screen_caught = by_type["SCREEN_FIRE_SUSPECTED"]["correct"]
    screen_total = screen_caught + real_false  # non-fire alerts: caught as a screen vs still sounded red

    since = datetime.now(timezone.utc) - timedelta(days=7)
    guard_alerts = db.query(Event).filter(Event.event_type.in_(GUARD_TYPES), Event.timestamp >= since).count()

    return {
        "by_type": by_type,
        "alert_precision": round(real_correct / real_answered, 3) if real_answered else None,
        "real_answered": real_answered,
        "false_alarm_filter": {
            "caught_as_screen": screen_caught,
            "still_red_false_alarms": real_false,
            "caught_rate": round(screen_caught / screen_total, 3) if screen_total else None,
        },
        "unanswered_total": sum(item["unanswered"] for item in by_type.values()),
        "daily": [{"date": day.isoformat(), **values} for day, values in daily.items()],
        "dataset": _dataset_counts(),
        "guard_alerts_7d": guard_alerts,
    }
