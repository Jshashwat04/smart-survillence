"""Turns fire/smoke alerts plus the operator's answer into training data.

Layout (under settings.FEEDBACK_DATASET_DIR, default ../datasets/fire_feedback):
    raw/<stem>.jpg     clean camera frame saved when the alert fired (no drawings)
    labels/<stem>.txt  YOLO label file, written when the operator gives feedback
    meta/<stem>.json   everything about the sample (answer, note, boxes, times)

scripts/export_fire_dataset.py later builds a train/val dataset from these.
"""
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2

from app.core.config import settings

logger = logging.getLogger("sentinelai.feedback_dataset")

# Same class order as the installed fire model (class 0 smoke, class 1 fire).
CLASS_IDS = {"smoke": 0, "fire": 1, "screen_fire": 2}

# Notes that mean "this fire was on a screen" when a red FIRE alert was marked a false alarm
SCREEN_NOTE = re.compile(r"phone|mobile|screen|laptop|monitor|tv|television|video|display|tablet", re.I)


def dataset_root() -> Path:
    root = settings.resolve_path(settings.FEEDBACK_DATASET_DIR)
    for sub in ("raw", "labels", "meta"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(text)).strip("-") or "cam"


def save_raw_frame(frame, camera_id: str, event_type: str) -> Optional[str]:
    """Save the untouched frame. Returns a path relative to the dataset root."""
    if not settings.SAVE_RAW_FRAMES:
        return None
    try:
        root = dataset_root()
        stem = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{_safe(camera_id)}_{event_type.lower()}"
        path = root / "raw" / f"{stem}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            return None
        return f"raw/{stem}.jpg"
    except Exception as exc:
        logger.warning("Could not save raw frame: %s", exc)
        return None


def boxes_from_detections(detections: Sequence[Any], kind: str, width: int, height: int) -> List[Dict[str, Any]]:
    """Boxes of one hazard kind ('fire' or 'smoke'), normalised to 0..1."""
    boxes = []
    for det in detections:
        name = str(det.class_name).lower()
        if name != kind or name not in CLASS_IDS:
            continue
        x1, y1, x2, y2 = det.bbox
        x1, x2 = sorted((max(0.0, min(float(x1), width)), max(0.0, min(float(x2), width))))
        y1, y2 = sorted((max(0.0, min(float(y1), height)), max(0.0, min(float(y2), height))))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        boxes.append({
            "class": name,
            "confidence": round(float(det.confidence), 3),
            "xyxy_norm": [x1 / width, y1 / height, x2 / width, y2 / height],
        })
    return boxes


def decide_training_use(event_type: str, answer: str) -> str:
    """'positive' = the boxes are real; 'negative' = nothing here is a real fire/smoke.

    FIRE / SMOKE alert:      Correct -> positive, False alarm -> negative.
    SCREEN_FIRE_SUSPECTED:   Correct (it is a screen) -> negative,
                             False alarm (it was a real fire) -> positive.
    """
    if event_type == "SCREEN_FIRE_SUSPECTED":
        return "negative" if answer == "correct" else "positive"
    return "positive" if answer == "correct" else "negative"


def is_screen_sample(meta: Dict[str, Any]) -> bool:
    """True when the frame shows fire on a screen (phone, laptop, TV): train it as class screen_fire.

    - SCREEN_FIRE_SUSPECTED answered Correct (it was a screen).
    - FIRE alert answered False alarm with a note naming a phone/screen/laptop/...
    """
    event_type = str(meta.get("event_type", "")).upper()
    answer = meta.get("answer")
    if event_type == "SCREEN_FIRE_SUSPECTED":
        return answer == "correct"
    if event_type == "FIRE" and answer == "false_alarm":
        return bool(SCREEN_NOTE.search(str(meta.get("note") or "")))
    return False


def screen_label_lines(meta: Dict[str, Any]) -> List[str]:
    """YOLO label lines for a screen sample: the detector's fire boxes, relabelled screen_fire."""
    boxes = [dict(box, **{"class": "screen_fire"}) for box in meta.get("boxes", []) if box.get("class") == "fire"]
    return _yolo_lines(boxes)


def _yolo_lines(boxes: Sequence[Dict[str, Any]]) -> List[str]:
    lines = []
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy_norm"]
        lines.append(
            f"{CLASS_IDS[box['class']]} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
            f"{x2 - x1:.6f} {y2 - y1:.6f}"
        )
    return lines


def record_feedback(
    event_id: int,
    event_type: str,
    camera_id: str,
    extra_data: Dict[str, Any],
    answer: str,
    note: Optional[str],
    username: str,
    event_time: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    """Write the label and metadata for one answered alert. Safe to call again
    for the same alert: the files are overwritten, so there are no duplicates.
    Returns the metadata, or None if the alert has no saved raw frame (older alerts)."""
    raw_rel = extra_data.get("raw_frame")
    if not raw_rel:
        return None
    root = dataset_root()
    if not (root / raw_rel).exists():
        return None

    stem = Path(raw_rel).stem
    use = decide_training_use(event_type, answer)
    boxes = list(extra_data.get("boxes") or [])
    label_lines = _yolo_lines(boxes) if use == "positive" else []
    (root / "labels" / f"{stem}.txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

    meta = {
        "stem": stem,
        "image": raw_rel,
        "event_id": event_id,
        "event_type": event_type,
        "camera_id": camera_id,
        "frame_size": extra_data.get("frame_size"),
        "answer": answer,
        "training_use": use,
        "note": (note or "").strip() or None,
        "boxes": boxes,
        "box_count": len(label_lines),
        "event_time": (event_time or datetime.now(timezone.utc)).isoformat(),
        "answered_at": datetime.now(timezone.utc).isoformat(),
        "answered_by": username,
        "detector_confidence": extra_data.get("max_confidence"),
        "screen_class": extra_data.get("screen_class"),
    }
    (root / "meta" / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


_MISSED_STEM = re.compile(r"^\d{8}_\d{6}_\d{6}_[A-Za-z0-9-]+_missed_fire$")


def is_missed_fire_stem(stem: str) -> bool:
    return bool(_MISSED_STEM.match(stem))


def record_missed_fire(
    stem: str,
    boxes: Sequence[Dict[str, Any]],
    note: Optional[str],
    username: str,
    camera_id: str,
) -> Optional[Dict[str, Any]]:
    """The operator saw fire/smoke the system missed: save the boxes they drew as a positive sample."""
    if not is_missed_fire_stem(stem):
        return None
    root = dataset_root()
    image_rel = f"raw/{stem}.jpg"
    if not (root / image_rel).exists():
        return None

    clean = []
    for box in boxes:
        kind = str(box.get("class", "")).lower()
        x1, y1, x2, y2 = [min(1.0, max(0.0, float(v))) for v in box["xyxy_norm"]]
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if kind in CLASS_IDS and (x2 - x1) > 0.002 and (y2 - y1) > 0.002:
            clean.append({"class": kind, "confidence": None, "xyxy_norm": [x1, y1, x2, y2]})
    if not clean:
        return None

    lines = _yolo_lines(clean)
    (root / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    now = datetime.now(timezone.utc).isoformat()
    meta = {
        "stem": stem,
        "image": image_rel,
        "event_id": None,
        "event_type": "MISSED_FIRE",
        "camera_id": camera_id,
        "frame_size": None,
        "answer": "missed_fire",
        "training_use": "positive",
        "note": (note or "").strip() or None,
        "boxes": clean,
        "box_count": len(lines),
        "event_time": now,
        "answered_at": now,
        "answered_by": username,
        "detector_confidence": None,
        "screen_class": None,
    }
    (root / "meta" / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def discard_pending_missed_fire(stem: str) -> bool:
    """Remove a captured frame the operator cancelled. Only touches a missed-fire
    capture that has no saved answer yet; answered samples are never deleted."""
    if not is_missed_fire_stem(stem):
        return False
    root = dataset_root()
    if (root / "meta" / f"{stem}.json").exists():
        return False
    image = root / "raw" / f"{stem}.jpg"
    if not image.exists():
        return False
    image.unlink()
    return True
