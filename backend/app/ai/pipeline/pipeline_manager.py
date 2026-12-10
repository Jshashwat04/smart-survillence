import asyncio
import logging
from typing import Dict, Optional, Any, List, Tuple
import cv2

from app.ai.pipeline.surveillance_pipeline import SurveillancePipeline
from app.ai.detector.yolo_detector import YOLODetector
from app.ai.detector.fire_detector import FireDetector
from app.ai.detector.pose_detector import PoseDetector
from app.ai.detector.screen_detector import ScreenDetector
from app.core.config import settings

logger = logging.getLogger("sentinelai.pipeline_manager")


class PipelineManager:
    """
    Manages the lifecycle of all active surveillance pipelines.

    Maintains a registry of running pipelines keyed by camera database ID.
    Provides a shared YOLODetector instance (model loaded once, shared across cameras).
    Thread-safe registry via asyncio (called from async context).
    """

    def __init__(self):
        # camera_db_id → SurveillancePipeline
        self._pipelines: Dict[int, SurveillancePipeline] = {}
        self._detector: Optional[YOLODetector] = None
        self._fire_detector: Optional[FireDetector] = None
        self._event_callback = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def initialize(self, event_callback, loop: asyncio.AbstractEventLoop) -> None:
        """
        Initialize the manager with the event callback and event loop.
        Called once at application startup.
        """
        self._event_callback = event_callback
        self._loop = loop
        cv2.setNumThreads(settings.CPU_THREADS)
        self._detector = YOLODetector(
            model_path=str(settings.get_model_path()),
            confidence_threshold=settings.CONFIDENCE_THRESHOLD,
            iou_threshold=settings.IOU_THRESHOLD,
            inference_width=settings.INFERENCE_WIDTH,
            use_gpu=settings.USE_GPU,
            cpu_threads=settings.CPU_THREADS,
        )
        # Attempt to pre-load the model (non-blocking — failure is handled gracefully)
        if settings.get_model_path().exists():
            self._detector.load_model()
        else:
            logger.warning(
                f"YOLO model not found at {settings.MODEL_PATH}. "
                "Run scripts/download_model.py to download it. "
                "Detection will be disabled until the model is available."
            )
        self._fire_detector = None
        if settings.FIRE_DETECTION_ENABLED:
            self._fire_detector = FireDetector(
                model_path=str(settings.get_fire_model_path()),
                confidence_threshold=settings.FIRE_CONFIDENCE_THRESHOLD,
                inference_width=settings.FIRE_INFERENCE_WIDTH,
                use_gpu=settings.USE_GPU,
                cpu_threads=settings.CPU_THREADS,
            )
            # Loads once; if the weights are missing it logs one warning and stays inactive
            self._fire_detector.load_model()
        else:
            logger.info("Fire detection disabled (FIRE_DETECTION_ENABLED=false)")
        self._screen_detector = None
        if settings.SCREEN_MODEL_ENABLED:
            self._screen_detector = ScreenDetector(
                model_path=str(settings.get_screen_model_path()),
                confidence_threshold=settings.SCREEN_MODEL_CONFIDENCE,
            )
            self._screen_detector.load_model()  # one warning and stays off if weights are missing
        self._pose_detector = None
        if settings.POSE_ENABLED:
            self._pose_detector = PoseDetector(
                model_path=str(settings.get_pose_model_path()),
                confidence_threshold=settings.POSE_CONFIDENCE_THRESHOLD,
                inference_width=settings.POSE_INFERENCE_WIDTH,
            )
            self._pose_detector.load_model()  # one warning and stays off if weights are missing
        logger.info("PipelineManager initialized")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def start_camera(
        self,
        camera_db_id: int,
        camera_id: str,
        source: str,
        zones: List[Dict[str, Any]],
        tracking_enabled: bool = True,
    ) -> bool:
        """
        Start surveillance for a camera.

        Returns True if started successfully, False if already running or no model.
        """
        if camera_db_id in self._pipelines:
            pipeline = self._pipelines[camera_db_id]
            if pipeline.state.is_running or pipeline.is_alive():
                # is_alive covers the few seconds while the camera is still opening;
                # starting again then would leak a second pipeline fighting for the webcam.
                logger.info(f"Camera {camera_id} already running or starting")
                return True
            # Remove stale pipeline
            pipeline.stop()
            del self._pipelines[camera_db_id]

        if self._detector is None:
            logger.error("PipelineManager not initialized")
            return False

        pipeline = SurveillancePipeline(
            camera_db_id=camera_db_id,
            camera_id=camera_id,
            source=source,
            zones=zones,
            detector=self._detector,
            event_callback=self._event_callback,
            tracking_enabled=tracking_enabled,
            fire_detector=self._fire_detector,
            pose_detector=self._pose_detector,
            screen_detector=self._screen_detector,
        )

        self._pipelines[camera_db_id] = pipeline
        pipeline.start(self._loop)
        logger.info(f"Started pipeline for camera {camera_id} (db_id={camera_db_id})")
        return True

    def stop_camera(self, camera_db_id: int) -> bool:
        """Stop surveillance for a specific camera."""
        pipeline = self._pipelines.get(camera_db_id)
        if pipeline is None:
            return False
        pipeline.stop()
        del self._pipelines[camera_db_id]
        logger.info(f"Stopped pipeline for camera db_id={camera_db_id}")
        return True

    def stop_all(self) -> None:
        """Stop all active pipelines. Called on application shutdown."""
        for camera_db_id, pipeline in list(self._pipelines.items()):
            try:
                pipeline.stop()
            except Exception as e:
                logger.error(f"Error stopping pipeline {camera_db_id}: {e}")
        self._pipelines.clear()
        logger.info("All pipelines stopped")

    def get_frame(self, camera_db_id: int) -> Optional[bytes]:
        """Return the latest JPEG frame for a camera (for MJPEG streaming)."""
        pipeline = self._pipelines.get(camera_db_id)
        if pipeline is None:
            return None
        return pipeline.get_jpeg_frame()

    def get_raw_frame(self, camera_db_id: int):
        """A copy of the newest untouched camera frame, or None if the camera is not running."""
        pipeline = self._pipelines.get(camera_db_id)
        frame = pipeline.state.last_frame if pipeline is not None else None
        return None if frame is None else frame.copy()

    def get_frame_snapshot(self, camera_db_id: int) -> Tuple[int, Optional[bytes]]:
        pipeline = self._pipelines.get(camera_db_id)
        if pipeline is None:
            return 0, None
        return pipeline.get_frame_snapshot()

    def update_zones(self, camera_db_id: int, zones: List[Dict[str, Any]]) -> None:
        """Hot-update zones for a running pipeline without restarting it."""
        pipeline = self._pipelines.get(camera_db_id)
        if pipeline:
            pipeline.update_zones(zones)

    def get_status(self, camera_db_id: int) -> Optional[Dict[str, Any]]:
        """Return runtime status for a camera."""
        pipeline = self._pipelines.get(camera_db_id)
        if pipeline is None:
            return None
        return pipeline.get_status()

    def get_all_statuses(self) -> Dict[int, Dict[str, Any]]:
        """Return statuses for all active pipelines."""
        return {cid: self.get_status(cid) for cid in self._pipelines}

    @property
    def model_loaded(self) -> bool:
        return self._detector is not None and self._detector.is_loaded

    @property
    def model_error(self) -> Optional[str]:
        return self._detector.load_error if self._detector else "Manager not initialized"

    @property
    def fire_model_loaded(self) -> bool:
        return self._fire_detector is not None and self._fire_detector.is_loaded

    @property
    def fire_model_error(self) -> Optional[str]:
        if self._fire_detector is None:
            return "Fire detection disabled"
        return self._fire_detector.disabled_reason

    @property
    def screen_model_loaded(self) -> bool:
        return self._screen_detector is not None and self._screen_detector.is_loaded

    @property
    def screen_model_error(self) -> Optional[str]:
        if self._screen_detector is None:
            return "Screen detector disabled"
        return self._screen_detector.disabled_reason

    @property
    def pose_model_loaded(self) -> bool:
        return self._pose_detector is not None and self._pose_detector.is_loaded

    @property
    def pose_model_error(self) -> Optional[str]:
        if self._pose_detector is None:
            return "Pose mapping disabled"
        return self._pose_detector.disabled_reason

    @property
    def avg_inference_ms(self) -> float:
        return self._detector.avg_inference_ms if self._detector else 0.0

    @property
    def active_camera_count(self) -> int:
        return sum(1 for p in self._pipelines.values() if p.state.is_running)


# Global singleton — imported by services and API routers
pipeline_manager = PipelineManager()
