import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np
from app.core.config import settings

logger = logging.getLogger("sentinelai.evidence")

SEVERITY_COLORS = {
    "CRITICAL": (0, 0, 220),
    "HIGH": (0, 100, 255),
    "MEDIUM": (0, 165, 255),
    "LOW": (0, 200, 100),
}

CLASS_COLORS = {
    "person": (50, 220, 100),
    "car": (0, 200, 255),
    "truck": (0, 160, 255),
    "fire": (0, 60, 255),
    "smoke": (170, 170, 170),
    "default": (180, 180, 180),
}


def draw_detections(frame, detections, event_type=None, severity=None):
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(c) for c in det.bbox]
        color = CLASS_COLORS.get(det.class_name, CLASS_COLORS["default"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = det.class_name.upper()
        if det.track_id is not None:
            label += f"  ID:{det.track_id}"
        label += f"  {det.confidence:.0%}"

        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(y1 - 5, lh + 4)
        cv2.rectangle(annotated, (x1, ly - lh - 4), (x1 + lw + 4, ly + 2), color, -1)
        cv2.putText(annotated, label, (x1 + 2, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    if event_type and severity:
        banner_color = SEVERITY_COLORS.get(severity, (100, 100, 100))
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), banner_color, -1)
        cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0, annotated)
        banner_text = f"{event_type.replace('_', ' ')} DETECTED  [{severity}]"
        cv2.putText(annotated, banner_text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, ts, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return annotated


def capture_evidence(frame, camera_id, event_type, severity="MEDIUM", detections=None):
    """
    Save an annotated evidence screenshot.
    Returns relative path from EVIDENCE_DIR root, or None on failure.
    """
    if not settings.SNAPSHOT_ENABLED:
        return None
    try:
        annotated = draw_detections(frame, detections or [], event_type, severity)
        now = datetime.now()
        rel_dir = Path(f"camera_{camera_id}") / now.strftime("%Y") / now.strftime("%m") / now.strftime("%d")
        abs_dir = settings.get_evidence_path() / rel_dir
        abs_dir.mkdir(parents=True, exist_ok=True)

        ts_str = now.strftime("%H%M%S_%f")[:13]
        filename = f"event_{ts_str}_{event_type.lower()}.jpg"
        abs_path = abs_dir / filename
        cv2.imwrite(str(abs_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        logger.debug(f"Evidence saved: {rel_dir / filename}")
        return str(rel_dir / filename)
    except Exception as e:
        logger.error(f"Failed to save evidence: {e}", exc_info=True)
        return None
