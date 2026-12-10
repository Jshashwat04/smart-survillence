"""Screen detector: finds phone / laptop / tablet / TV / desktop screens.

Used only as a second opinion when a fire alert is about to be raised: if the fire sits
inside a detected screen, the alert becomes the yellow "fire on a screen" warning.
Optional: missing weights log one warning and the feature stays off.

Weights come from the "Screen Detection YOLOv8" dataset (Mendeley Data, CC BY 4.0,
DOI 10.17632/kp89xh68p2.1, contributor Nanxi Su). Class names in that model are
desktop, laptop, phone, tablet, tv; any of them counts as a screen here.
"""
import logging
import threading
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from app.ai.detector.yolo_detector import DetectionResult

logger = logging.getLogger(__name__)


CROP_SCALE = 3.0  # zoomed second look: crop this many times the fire box size


def box_center_inside(inner: Sequence[float], outer: Sequence[float]) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2.0, (inner[1] + inner[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


class ScreenDetector:
    def __init__(self, model_path: str, confidence_threshold: float = 0.30, inference_width: int = 640):
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.inference_width = inference_width
        self._model = None
        self._lock = threading.Lock()
        self._load_attempted = False
        self._disabled_reason: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def disabled_reason(self) -> Optional[str]:
        return self._disabled_reason

    def load_model(self) -> bool:
        with self._lock:
            if self._model is not None:
                return True
            if self._load_attempted:
                return False
            self._load_attempted = True
            if not self.model_path.exists():
                self._disabled_reason = (
                    f"Screen detector weights not found at '{self.model_path}'. "
                    "Close-up phone/laptop checks are inactive until you add them."
                )
                logger.warning(self._disabled_reason)
                return False
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(self.model_path))
                logger.info("Screen detector loaded from %s", self.model_path)
                return True
            except Exception as exc:
                self._disabled_reason = f"Screen detector failed to load: {exc}"
                logger.warning(self._disabled_reason)
                return False

    def detect(self, frame: np.ndarray) -> List[DetectionResult]:
        if self._model is None and not self.load_model():
            return []
        found: List[DetectionResult] = []
        results = self._model(frame, imgsz=self.inference_width, conf=self.confidence_threshold, verbose=False)
        for result in results:
            names = result.names
            for box in result.boxes:
                found.append(
                    DetectionResult(
                        class_name=str(names[int(box.cls)]),
                        confidence=float(box.conf),
                        bbox=[float(v) for v in box.xyxy[0].tolist()],
                    )
                )
        return found

    def screen_around(self, frame: np.ndarray, fire_bbox: Sequence[float]) -> Optional[DetectionResult]:
        """The most confident screen whose box contains the centre of the fire box, if any."""
        best = self._best_containing(self.detect(frame), fire_bbox)
        if best is not None:
            return best

        # Second look: zoom in around the fire. A phone held at medium distance is often only
        # recognised once it fills more of the picture (measured: 17 of 26 saved samples
        # via the zoomed look alone, versus 10 of 26 on the full frame alone).
        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = fire_bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        half_w = max((x2 - x1) * CROP_SCALE / 2.0, 80.0)
        half_h = max((y2 - y1) * CROP_SCALE / 2.0, 60.0)
        left, top = max(0, int(cx - half_w)), max(0, int(cy - half_h))
        right, bottom = min(frame_w, int(cx + half_w)), min(frame_h, int(cy + half_h))
        if right - left < 32 or bottom - top < 32:
            return None
        shifted = [x1 - left, y1 - top, x2 - left, y2 - top]
        found = self._best_containing(self.detect(frame[top:bottom, left:right]), shifted)
        if found is None:
            return None
        found.bbox = [
            found.bbox[0] + left,
            found.bbox[1] + top,
            found.bbox[2] + left,
            found.bbox[3] + top,
        ]
        return found

    @staticmethod
    def _best_containing(detections: List[DetectionResult], fire_bbox: Sequence[float]) -> Optional[DetectionResult]:
        best: Optional[DetectionResult] = None
        for det in detections:
            if box_center_inside(fire_bbox, det.bbox) and (best is None or det.confidence > best.confidence):
                best = det
        return best
