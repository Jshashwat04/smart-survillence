import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

logger = logging.getLogger("sentinelai.detector")


@dataclass
class DetectionResult:
    """Single object detection result from the YOLO model."""
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2] pixel coordinates
    track_id: Optional[int] = None
    class_id: int = 0

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


class YOLODetector:
    """
    Wraps the ultralytics YOLO model for object detection and tracking.
    Loads lazily on first inference call. Supports CPU and CUDA with automatic fallback.
    """

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        inference_width: int = 640,
        use_gpu: bool = False,
        cpu_threads: int = 4,
    ):
        if cpu_threads < 1:
            raise ValueError("cpu_threads must be at least 1")
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.inference_width = inference_width
        self.use_gpu = use_gpu
        self.cpu_threads = cpu_threads
        self._model = None
        self._device = None
        self._model_loaded = False
        self._load_error: Optional[str] = None
        self.inference_times: List[float] = []
        self._inference_lock = threading.RLock()
        self._model_load_lock = threading.Lock()

    def _get_device(self) -> str:
        if not self.use_gpu:
            return "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                logger.info("CUDA available — using GPU for inference")
                return "0"
        except ImportError:
            pass
        logger.info("GPU not available — falling back to CPU")
        return "cpu"

    def load_model(self) -> bool:
        """Load the YOLO model. Returns True on success."""
        with self._model_load_lock:
            return self._load_model()

    def _load_model(self) -> bool:
        if self._model_loaded:
            return True
        if not self.model_path.exists():
            self._load_error = (
                f"AI model not found at '{self.model_path}'. "
                "Run: python scripts/download_model.py"
            )
            logger.error(self._load_error)
            return False
        try:
            from ultralytics import YOLO
            import torch
            self._device = self._get_device()
            if self._device == "cpu":
                torch.set_num_threads(self.cpu_threads)
                logger.info("Using %d CPU threads for inference", self.cpu_threads)
            logger.info(f"Loading YOLO model from {self.model_path} on {self._device}...")
            self._model = YOLO(str(self.model_path))
            # Warm-up pass
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            self._model.predict(
                dummy,
                imgsz=self.inference_width,
                device=self._device,
                verbose=False,
            )
            self._model_loaded = True
            logger.info("YOLO model loaded and warmed up successfully")
            return True
        except Exception as e:
            self._load_error = f"Failed to load model: {e}"
            logger.error(self._load_error, exc_info=True)
            return False

    @property
    def is_loaded(self) -> bool:
        return self._model_loaded

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: Optional[float] = None,
    ) -> List[DetectionResult]:
        """Run object detection without tracking.

        confidence_threshold overrides the default for this one call.
        """
        if not self._model_loaded:
            if not self.load_model():
                return []
        start = time.perf_counter()
        try:
            with self._inference_lock:
                results = self._model.predict(
                    frame,
                    conf=self.confidence_threshold if confidence_threshold is None else confidence_threshold,
                    iou=self.iou_threshold,
                    imgsz=self.inference_width,
                    device=self._device,
                    verbose=False,
                    stream=False,
                )
                self._record_time(time.perf_counter() - start)
        except Exception as e:
            logger.error(f"Inference error: {e}")
            return []
        return self._parse_results(results)

    def detect_with_tracking(self, frame: np.ndarray) -> List[DetectionResult]:
        """Run detection + ByteTrack tracking. Returns detections with track IDs."""
        if not self._model_loaded:
            if not self.load_model():
                return []
        start = time.perf_counter()
        try:
            with self._inference_lock:
                results = self._model.track(
                    frame,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    imgsz=self.inference_width,
                    device=self._device,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )
                self._record_time(time.perf_counter() - start)
        except Exception as e:
            logger.warning(f"Tracking error, falling back to detection: {e}")
            return self.detect(frame)
        return self._parse_results(results, with_tracking=True)

    def _parse_results(self, results, with_tracking: bool = False) -> List[DetectionResult]:
        detections = []
        if not results:
            return detections
        result = results[0]
        if result.boxes is None:
            return detections
        boxes = result.boxes
        names = result.names
        for i in range(len(boxes)):
            try:
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                xyxy = boxes.xyxy[i].tolist()
                class_name = names.get(cls_id, f"class_{cls_id}")
                track_id = None
                if with_tracking and boxes.id is not None:
                    track_id = int(boxes.id[i].item())
                detections.append(DetectionResult(
                    class_name=class_name,
                    confidence=conf,
                    bbox=xyxy,
                    track_id=track_id,
                    class_id=cls_id,
                ))
            except Exception as e:
                logger.debug(f"Error parsing detection {i}: {e}")
        return detections

    def _record_time(self, elapsed: float) -> None:
        self.inference_times.append(elapsed)
        if len(self.inference_times) > 30:
            self.inference_times.pop(0)

    @property
    def avg_inference_ms(self) -> float:
        with self._inference_lock:
            if not self.inference_times:
                return 0.0
            return (sum(self.inference_times) / len(self.inference_times)) * 1000
