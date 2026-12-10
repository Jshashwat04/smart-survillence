import logging
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np

from app.ai.detector.yolo_detector import DetectionResult, YOLODetector

logger = logging.getLogger("sentinelai.fire_detector")


def normalize_fire_class(name: str) -> Optional[str]:
    """
    Map whatever a fire/smoke model calls its classes to "fire" or "smoke".

    Public datasets use names like "fire", "Fire", "flame", "smoke", "Smoke".
    Anything else (e.g. a "person" class in a merged model) returns None and
    is ignored by the fire detector.
    """
    cleaned = str(name).strip().lower().replace("_", " ").replace("-", " ")
    if "screen" in cleaned or "fake" in cleaned:
        return "screen_fire"  # fire shown on a phone/laptop/TV: never a real fire
    if "smoke" in cleaned:
        return "smoke"
    if "fire" in cleaned or "flame" in cleaned:
        return "fire"
    return None


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def split_screen_fire(detections: List[DetectionResult]):
    """Prepare model output for the fire rule when the model has a screen_fire class.

    Returns (rule_input, screen_count): screen_fire boxes are passed on as "fire" hits marked
    with from_screen_model=True (so the yellow screen warning still appears); a plain fire
    box that mostly overlaps a similar-or-stronger screen_fire box is dropped.
    """
    screens = [d for d in detections if d.class_name == "screen_fire"]
    if not screens:
        return list(detections), 0
    rule_input: List[DetectionResult] = []
    for det in detections:
        if det.class_name == "screen_fire":
            converted = DetectionResult("fire", det.confidence, list(det.bbox), det.track_id, det.class_id)
            converted.from_screen_model = True  # survives in the rule's history
            rule_input.append(converted)
        elif det.class_name == "fire" and any(
            _iou(det.bbox, s.bbox) > 0.4 and s.confidence >= 0.8 * det.confidence for s in screens
        ):
            continue
        else:
            rule_input.append(det)
    return rule_input, len(screens)


class FireDetector:
    """
    Fire and smoke detector: a separate YOLO model with its own weights.

    It reuses YOLODetector for loading and inference, then keeps only fire and
    smoke detections under normalized class names. If the weights are missing
    or fail to load, the detector disables itself once (one log line) and
    returns no detections, so the rest of the pipeline keeps working.
    """

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.40,
        inference_width: int = 640,
        use_gpu: bool = False,
        cpu_threads: int = 4,
    ):
        self.model_path = Path(model_path)
        self._inner = YOLODetector(
            model_path=str(model_path),
            confidence_threshold=confidence_threshold,
            inference_width=inference_width,
            use_gpu=use_gpu,
            cpu_threads=cpu_threads,
        )
        self._lock = threading.Lock()
        self._disabled_reason: Optional[str] = None
        self._load_attempted = False

    @property
    def weights_present(self) -> bool:
        return self.model_path.exists()

    @property
    def is_loaded(self) -> bool:
        return self._inner.is_loaded

    @property
    def disabled_reason(self) -> Optional[str]:
        return self._disabled_reason

    def load_model(self) -> bool:
        """Load the weights once. Returns True when ready to detect."""
        with self._lock:
            if self._inner.is_loaded:
                return True
            if self._load_attempted:
                return False
            self._load_attempted = True
            if not self.weights_present:
                self._disabled_reason = (
                    f"Fire/smoke weights not found at '{self.model_path}'. "
                    "Fire detection is inactive until you add them "
                    "(see docs/FIRE_DETECTION.md)."
                )
                logger.warning(self._disabled_reason)
                return False
            if not self._inner.load_model():
                self._disabled_reason = self._inner.load_error or "Fire model failed to load"
                return False
            self._warn_if_no_fire_classes()
            return True

    def _warn_if_no_fire_classes(self) -> None:
        try:
            names = self._inner._model.names
            values = names.values() if hasattr(names, "values") else names
            if not any(normalize_fire_class(n) for n in values):
                logger.warning(
                    "Fire model classes %s contain nothing named fire/flame/smoke; "
                    "no hazards can be reported. Check the model's class names.",
                    list(values),
                )
        except Exception:
            logger.debug("Could not inspect fire model class names", exc_info=True)

    def detect(self, frame: np.ndarray) -> List[DetectionResult]:
        """Return fire/smoke detections ("fire" or "smoke" class names only)."""
        if not self._inner.is_loaded and not self.load_model():
            return []
        found: List[DetectionResult] = []
        for det in self._inner.detect(frame):
            kind = normalize_fire_class(det.class_name)
            if kind is None:
                continue
            found.append(
                DetectionResult(
                    class_name=kind,
                    confidence=det.confidence,
                    bbox=det.bbox,
                    track_id=None,
                    class_id=det.class_id,
                )
            )
        return found
