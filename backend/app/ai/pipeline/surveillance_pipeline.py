import asyncio
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional
import cv2
import numpy as np
import supervision as sv

from app.ai.detector.yolo_detector import YOLODetector, DetectionResult
from app.ai.pipeline.camera import Camera
from app.ai.pipeline.screen_check import looks_like_big_screen, looks_like_screen_bezel
from app.services.feedback_dataset import boxes_from_detections, save_raw_frame
from app.ai.rules.intrusion_rule import IntrusionRule
from app.ai.rules.loitering_rule import LoiteringRule
from app.ai.rules.crowd_rule import CrowdRule
from app.ai.rules.abandoned_rule import AbandonedObjectRule
from app.ai.rules.fire_rule import FireRule, KindParams
from app.ai.rules.guard_rule import GuardRule
from app.ai.detector.motion_detector import MotionDetector
from app.ai.detector.tamper_detector import TamperDetector
from app.ai.detector.pose_detector import draw_poses
from app.ai.detector.fire_detector import split_screen_fire
from app.services.guard_service import guard_service
from app.ai.evidence.capture import capture_evidence
from app.core.config import settings

logger = logging.getLogger("sentinelai.pipeline")

SCREEN_DEVICE_CLASSES = {
    "cell phone",
    "computer monitor",
    "laptop",
    "mobile phone",
    "monitor",
    "remote",
    "screen",
    "smartphone",
    "television",
    "tv",
}
SCREEN_FIRE_BOX_COVERAGE = 0.8


@dataclass
class PipelineState:
    """Runtime state for a single camera's surveillance pipeline."""
    camera_db_id: int
    camera_id: str  # human-readable ID like "CAM-01"
    source: str     # file path, RTSP URL, or webcam index
    is_running: bool = False
    is_paused: bool = False
    frame_count: int = 0
    detection_count: int = 0
    fps: float = 0.0
    capture_fps: float = 0.0
    inference_fps: float = 0.0
    inference_ms: float = 0.0
    current_detections: List[DetectionResult] = field(default_factory=list)
    last_frame: Optional[np.ndarray] = None
    last_annotated_frame: Optional[np.ndarray] = None
    error_message: Optional[str] = None
    zones: List[Dict[str, Any]] = field(default_factory=list)


class SurveillancePipeline:
    """
    Main AI surveillance pipeline for a single camera.

    Runs in a background thread. Reads frames from a video source,
    runs detection + tracking, evaluates rules, generates events,
    captures evidence, and broadcasts updates via the event engine.

    Capture and inference run independently; the publishing loop annotates
    the newest available camera frame with cached detections.
    """

    def __init__(
        self,
        camera_db_id: int,
        camera_id: str,
        source: str,
        zones: List[Dict[str, Any]],
        detector: YOLODetector,
        event_callback,  # async callable(event_data: dict) → None
        tracking_enabled: bool = True,
        fire_detector: Optional[Any] = None,  # FireDetector or None (shared across cameras)
        pose_detector: Optional[Any] = None,  # PoseDetector or None (shared across cameras)
        screen_detector: Optional[Any] = None,  # ScreenDetector or None (shared across cameras)
    ):
        self.state = PipelineState(
            camera_db_id=camera_db_id,
            camera_id=camera_id,
            source=source,
        )
        self.state.zones = zones
        self.detector = detector
        self.event_callback = event_callback
        self.tracking_enabled = tracking_enabled
        self.fire_detector = fire_detector
        self.pose_detector = pose_detector
        self.screen_detector = screen_detector
        self._poses: List[Any] = []
        self._poses_at = 0.0
        self._pose_thread: Optional[threading.Thread] = None

        # Per-camera rule instances
        self.intrusion_rule = IntrusionRule(event_cooldown=settings.EVENT_COOLDOWN)
        self.loitering_rule = LoiteringRule(
            loitering_threshold=settings.LOITERING_THRESHOLD,
            event_cooldown=max(settings.EVENT_COOLDOWN, settings.LOITERING_THRESHOLD),
        )
        self.crowd_rule = CrowdRule(
            crowd_threshold=settings.CROWD_THRESHOLD,
            event_cooldown=settings.EVENT_COOLDOWN,
        )
        self.abandoned_rule = AbandonedObjectRule(
            abandoned_threshold=settings.ABANDONED_THRESHOLD,
        )
        self.fire_rule = FireRule(
            fire=KindParams(settings.FIRE_WINDOW, settings.FIRE_MIN_HITS, settings.FIRE_MIN_SECONDS),
            smoke=KindParams(settings.SMOKE_WINDOW, settings.SMOKE_MIN_HITS, settings.SMOKE_MIN_SECONDS),
            confidence_thresholds={
                "fire": settings.FIRE_CONFIDENCE_THRESHOLD,
                "smoke": settings.SMOKE_CONFIDENCE_THRESHOLD,
            },
            min_area_fraction=settings.FIRE_MIN_AREA_FRACTION,
            cooldown=settings.FIRE_EVENT_COOLDOWN,
        )
        # Guard mode (toggle/schedule on the dashboard): alert on people and larger movement
        self.motion_detector = MotionDetector(min_area_fraction=settings.GUARD_MOTION_MIN_AREA_FRACTION)
        self.guard_rule = GuardRule(
            person_seconds=settings.GUARD_PERSON_SECONDS,
            motion_seconds=settings.GUARD_MOTION_SECONDS,
            cooldown=settings.GUARD_EVENT_COOLDOWN,
        )
        self._guard_armed_at: Optional[float] = None
        self._guard_epoch = 0
        self.tamper_detector = TamperDetector(
            hold_seconds=settings.TAMPER_HOLD_SECONDS,
            cooldown_seconds=settings.TAMPER_EVENT_COOLDOWN,
        )
        self._tamper_epoch = 0
        self._guard_thread: Optional[threading.Thread] = None
        # Latest fire/smoke boxes for drawing; they expire so old boxes never linger
        self._fire_detections: List[DetectionResult] = []
        self._fire_detections_at = 0.0
        self._last_fire_check = 0.0

        self._thread: Optional[threading.Thread] = None
        self._detector_thread: Optional[threading.Thread] = None
        self._camera: Optional[Camera] = None
        self._stop_event = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._detection_lock = threading.Lock()
        self._tracker: Optional[sv.ByteTrack] = None
        self._detection_times: Deque[float] = deque(maxlen=8)
        self._detection_results_at = 0.0
        self._inference_times: Deque[float] = deque(maxlen=30)

        # Frame buffer for MJPEG streaming (thread-safe via lock)
        self._frame_lock = threading.Lock()
        self._jpeg_buffer: Optional[bytes] = None
        self._jpeg_sequence = 0


    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        """Start the pipeline in a background thread."""
        if self.state.is_running:
            logger.warning(f"Pipeline for {self.state.camera_id} already running")
            return
        self._loop = loop
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"pipeline-{self.state.camera_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info(f"Pipeline started for camera {self.state.camera_id}")

    def is_alive(self) -> bool:
        """True while the pipeline thread exists, including while the camera is still opening."""
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        """Signal the pipeline to stop and wait for thread exit."""
        self._stop_event.set()
        if self._camera:
            self._camera.stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=12.0)
            if self._thread.is_alive():
                logger.warning("Pipeline thread did not stop promptly for %s", self.state.camera_id)
        self.state.is_running = False
        logger.info(f"Pipeline stopped for camera {self.state.camera_id}")

    def get_jpeg_frame(self) -> Optional[bytes]:
        """Return the latest JPEG-encoded frame (thread-safe). Used for MJPEG streaming."""
        with self._frame_lock:
            return self._jpeg_buffer

    def get_frame_snapshot(self) -> tuple[int, Optional[bytes]]:
        with self._frame_lock:
            return self._jpeg_sequence, self._jpeg_buffer

    def get_status(self) -> Dict[str, Any]:
        with self._detection_lock:
            detections = list(self.state.current_detections)
            inference_ms = self.state.inference_ms
            inference_fps = self.state.inference_fps

        object_counts: Dict[str, int] = {}
        for detection in detections:
            if detection.class_name != "person":
                object_counts[detection.class_name] = object_counts.get(detection.class_name, 0) + 1
        return {
            "camera_id": self.state.camera_id,
            "is_running": self.state.is_running,
            "fps": round(self.state.fps, 1),
            "capture_fps": round(self.state.capture_fps, 1),
            "inference_fps": round(inference_fps, 1),
            "frame_count": self.state.frame_count,
            "detection_count": self.state.detection_count,
            "current_person_count": sum(
                1 for detection in detections if detection.class_name == "person"
            ),
            "current_object_counts": object_counts,
            "inference_ms": round(inference_ms, 1),
            "error_message": self.state.error_message,
        }

    def _get_display_snapshot(
        self, now: Optional[float] = None
    ) -> tuple[List[DetectionResult], float, float]:
        now = time.monotonic() if now is None else now
        with self._detection_lock:
            detections = list(self.state.current_detections)
            detections_at = self._detection_results_at
            fire_detections = list(self._fire_detections)
            fire_detections_at = self._fire_detections_at
            inference_ms = self.state.inference_ms
            inference_fps = self.state.inference_fps

        if now - detections_at > 1.0:
            detections = []
        if now - fire_detections_at <= 1.0:
            detections.extend(fire_detections)
        return detections, inference_ms, inference_fps

    def update_zones(self, zones: List[Dict[str, Any]]) -> None:
        """Hot-reload zone configuration without restarting the pipeline."""
        self.state.zones = zones
        logger.info(f"Zones updated for {self.state.camera_id}: {len(zones)} zones")

    # ──────────────────────────────────────────────────────────────────────────
    # Internal pipeline logic
    # ──────────────────────────────────────────────────────────────────────────

    def _run(self) -> None:
        """Publish the newest frame while capture and detection run in workers."""
        self.state.error_message = None
        camera = Camera(self.state.source)
        if not camera.start():
            self.state.error_message = camera.error_message or "Could not open video source"
            logger.error("Camera %s: %s", self.state.camera_id, self.state.error_message)
            self._notify_camera_status("error")
            return

        self._camera = camera
        if self._stop_event.is_set():
            camera.stop()
            return

        self._tracker = None
        self._detection_times.clear()
        self._inference_times.clear()
        self.state.inference_fps = 0.0
        self._detection_results_at = 0.0
        self.fire_rule.reset()
        self._fire_detections = []
        self._last_fire_check = 0.0
        self.state.is_running = True
        self._notify_camera_status("online")
        self._detector_thread = threading.Thread(
            target=self._detect_loop,
            args=(camera,),
            name=f"detector-{self.state.camera_id}",
            daemon=True,
        )
        self._detector_thread.start()
        self._guard_thread = threading.Thread(
            target=self._guard_loop,
            args=(camera,),
            name=f"guard-{self.state.camera_id}",
            daemon=True,
        )
        self._guard_thread.start()
        if self.pose_detector is not None and self.pose_detector.is_loaded:
            self._pose_thread = threading.Thread(
                target=self._pose_loop,
                args=(camera,),
                name=f"pose-{self.state.camera_id}",
                daemon=True,
            )
            self._pose_thread.start()

        last_frame_sequence = 0
        display_times: Deque[float] = deque(maxlen=30)
        stream_period = 1.0 / settings.STREAM_FPS
        next_stream_frame = time.perf_counter()
        try:
            while not self._stop_event.is_set():
                frame_sequence, frame = camera.get_latest_frame()
                if frame is None:
                    if camera.error_message:
                        self.state.error_message = camera.error_message
                        logger.warning("Camera %s: %s", self.state.camera_id, camera.error_message)
                        self._notify_camera_status("offline")
                        break
                    self._stop_event.wait(0.001)
                    continue

                now = time.perf_counter()
                if now < next_stream_frame:
                    self._stop_event.wait(max(0.001, next_stream_frame - now))
                    continue

                next_stream_frame = now + stream_period
                if frame_sequence != last_frame_sequence:
                    last_frame_sequence = frame_sequence
                    self.state.frame_count = frame_sequence
                self.state.capture_fps = camera.capture_fps

                display_times.append(now)
                if len(display_times) > 1:
                    measured_stream_fps = (len(display_times) - 1) / (
                        display_times[-1] - display_times[0] + 1e-9
                    )
                    self.state.fps = round(measured_stream_fps, 1)

                detections, inference_ms, inference_fps = self._get_display_snapshot()

                annotated = self._annotate_frame(
                    frame,
                    detections,
                    inference_ms=inference_ms,
                    inference_fps=inference_fps,
                    display_fps=self.state.fps,
                    capture_fps=self.state.capture_fps,
                )
                self._encode_frame_raw(annotated)
                self.state.last_frame = frame
                self.state.last_annotated_frame = annotated
        except Exception as exc:
            logger.error("Pipeline error (%s): %s", self.state.camera_id, exc, exc_info=True)
            self.state.error_message = str(exc)
            self._notify_camera_status("error")
        finally:
            self._stop_event.set()
            camera.stop()
            if self._detector_thread and self._detector_thread.is_alive():
                self._detector_thread.join(timeout=5.0)
                if self._detector_thread.is_alive():
                    logger.warning("Detector thread did not stop promptly for %s", self.state.camera_id)
            if self._guard_thread and self._guard_thread.is_alive():
                self._guard_thread.join(timeout=5.0)
            if self._pose_thread and self._pose_thread.is_alive():
                self._pose_thread.join(timeout=5.0)
            self._camera = None
            self.state.is_running = False
            logger.info("Pipeline thread exiting for camera %s", self.state.camera_id)

    def _detect_loop(self, camera: Camera) -> None:
        """Infer on the newest available frame without holding up publishing."""
        last_frame_sequence = 0
        processed_frames = 0
        inference_period = 1.0 / settings.INFERENCE_FPS
        next_inference_at = time.perf_counter()
        try:
            while not self._stop_event.is_set():
                frame_sequence, frame = camera.get_latest_frame()
                if frame is None or frame_sequence == last_frame_sequence:
                    if camera.error_message:
                        break
                    self._stop_event.wait(0.001)
                    continue

                now = time.perf_counter()
                if now < next_inference_at:
                    self._stop_event.wait(next_inference_at - now)
                    continue

                last_frame_sequence = frame_sequence
                next_inference_at = now + inference_period
                if frame_sequence % settings.FRAME_SKIP:
                    continue

                frame_height, frame_width = frame.shape[:2]
                inference_frame, scale_x, scale_y = self._resize_for_inference(frame)
                inference_started = time.perf_counter()
                detections = self.detector.detect(inference_frame)
                inference_ms = (time.perf_counter() - inference_started) * 1000
                detections = self._restore_detection_coordinates(detections, scale_x, scale_y)
                detections = self._track_detections(detections)
                processed_frames += 1
                self._inference_times.append(time.perf_counter())
                if len(self._inference_times) > 1:
                    elapsed = self._inference_times[-1] - self._inference_times[0]
                    inference_fps = (len(self._inference_times) - 1) / max(elapsed, 1e-6)
                else:
                    inference_fps = 0.0

                with self._detection_lock:
                    self.state.current_detections = detections
                    self._detection_results_at = time.monotonic()
                    self.state.inference_ms = inference_ms
                    self.state.inference_fps = inference_fps
                    self.state.detection_count += len(detections)

                if detections:
                    self._evaluate_rules(frame, detections, frame_width, frame_height)

                # Fire/smoke runs on its own slow schedule, even when nothing else is detected
                self._maybe_check_fire(frame, detections)

                if processed_frames % 100 == 0:
                    active_ids = [d.track_id for d in detections if d.track_id is not None]
                    self.intrusion_rule.cleanup_stale_tracks(active_ids)
                    self.loitering_rule.cleanup_stale_tracks(active_ids)
        except Exception as exc:
            logger.error("Detector error (%s): %s", self.state.camera_id, exc, exc_info=True)
            self.state.error_message = f"Detection failed: {exc}"
            self._notify_camera_status("error")

    @staticmethod
    def _resize_for_inference(frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        height, width = frame.shape[:2]
        target_width = settings.INFERENCE_WIDTH
        if width <= target_width:
            return frame, 1.0, 1.0

        target_height = max(1, round(height * target_width / width))
        resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
        return resized, width / target_width, height / target_height

    @staticmethod
    def _restore_detection_coordinates(
        detections: List[DetectionResult],
        scale_x: float,
        scale_y: float,
    ) -> List[DetectionResult]:
        if scale_x == 1.0 and scale_y == 1.0:
            return detections
        return [
            DetectionResult(
                class_name=detection.class_name,
                confidence=detection.confidence,
                bbox=[
                    detection.bbox[0] * scale_x,
                    detection.bbox[1] * scale_y,
                    detection.bbox[2] * scale_x,
                    detection.bbox[3] * scale_y,
                ],
                track_id=detection.track_id,
                class_id=detection.class_id,
            )
            for detection in detections
        ]

    def _track_detections(
        self, detections: List[DetectionResult]
    ) -> List[DetectionResult]:
        if not self.tracking_enabled:
            return detections

        self._detection_times.append(time.perf_counter())
        if self._tracker is None:
            if len(self._detection_times) < 3:
                return detections
            elapsed = self._detection_times[-1] - self._detection_times[0]
            detection_fps = (len(self._detection_times) - 1) / max(elapsed, 1e-6)
            frame_rate = max(1, round(detection_fps))
            self._tracker = sv.ByteTrack(frame_rate=frame_rate)
            logger.info(
                "ByteTrack initialized for %s at %.1f detection FPS",
                self.state.camera_id,
                detection_fps,
            )

        class_names = {d.class_id: d.class_name for d in detections}
        tracker_input = sv.Detections(
            xyxy=np.asarray([d.bbox for d in detections], dtype=np.float32).reshape(-1, 4),
            confidence=np.asarray([d.confidence for d in detections], dtype=np.float32),
            class_id=np.asarray([d.class_id for d in detections], dtype=np.int32),
        )
        tracked = self._tracker.update_with_detections(tracker_input)
        tracked_detections = []
        for index, bbox in enumerate(tracked.xyxy):
            class_id = int(tracked.class_id[index]) if tracked.class_id is not None else -1
            confidence = (
                float(tracked.confidence[index])
                if tracked.confidence is not None
                else 0.0
            )
            track_id = (
                int(tracked.tracker_id[index])
                if tracked.tracker_id is not None
                else None
            )
            tracked_detections.append(
                DetectionResult(
                    class_name=class_names.get(class_id, f"class_{class_id}"),
                    confidence=confidence,
                    bbox=bbox.tolist(),
                    track_id=track_id,
                    class_id=class_id,
                )
            )
        return tracked_detections

    def _fresh_detections(self) -> List[DetectionResult]:
        """Latest model detections, or none if they are too old to trust."""
        with self._detection_lock:
            if time.monotonic() - self._detection_results_at > 0.6:
                return []
            return list(self.state.current_detections)

    def _pose_loop(self, camera: Camera) -> None:
        """Body-point mapping on its own thread at POSE_FPS; never blocks the preview."""
        period = 1.0 / settings.POSE_FPS
        last_sequence = 0
        try:
            while not self._stop_event.is_set():
                sequence, frame = camera.get_latest_frame()
                if frame is None or sequence == last_sequence:
                    if camera.error_message:
                        break
                    self._stop_event.wait(0.01)
                    continue
                last_sequence = sequence
                started = time.perf_counter()
                poses = self.pose_detector.detect(frame)
                with self._detection_lock:
                    self._poses = poses
                    self._poses_at = time.monotonic()
                spare = period - (time.perf_counter() - started)
                if spare > 0:
                    self._stop_event.wait(spare)
        except Exception as exc:
            logger.error("Pose loop error (%s): %s", self.state.camera_id, exc, exc_info=True)

    def _guard_loop(self, camera: Camera) -> None:
        """Guard checks run on their own thread, faster than the AI model, so quick movement is not missed."""
        period = 1.0 / settings.GUARD_CHECK_FPS
        last_sequence = 0
        try:
            while not self._stop_event.is_set():
                sequence, frame = camera.get_latest_frame()
                if frame is None or sequence == last_sequence:
                    if camera.error_message:
                        break
                    self._stop_event.wait(0.005)
                    continue
                last_sequence = sequence
                started = time.perf_counter()
                self._evaluate_tamper(frame)
                self._evaluate_guard(frame, self._fresh_detections())
                spare = period - (time.perf_counter() - started)
                if spare > 0:
                    self._stop_event.wait(spare)
        except Exception as exc:
            logger.error("Guard loop error (%s): %s", self.state.camera_id, exc, exc_info=True)

    @staticmethod
    def _object_near_motion(box, detections: List[DetectionResult]) -> Optional[str]:
        """Name of a detected object (chair, bottle...) that the movement overlaps, if any."""
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        for detection in detections:
            if detection.class_name == "person":
                continue
            x1, y1, x2, y2 = detection.bbox
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return detection.class_name
        return None

    def _evaluate_tamper(self, frame: np.ndarray) -> None:
        """Camera tamper check (covered / blurred / moved); runs whenever the camera runs."""
        if not settings.TAMPER_ENABLED:
            return
        try:
            if guard_service.rearm_epoch() != self._tamper_epoch:
                self._tamper_epoch = guard_service.rearm_epoch()
                self.tamper_detector.clear_cooldowns()  # operator acknowledged
            alert = self.tamper_detector.check(time.monotonic(), frame)
            if alert is None:
                return
            self._fire_event(
                event_type="CAMERA_TAMPER",
                severity="CRITICAL",
                description=alert.detail,
                frame=frame,
                detections=[],
                extra={"tamper_kind": alert.kind},
            )
        except Exception as exc:
            logger.warning("Tamper check error (%s): %s", self.state.camera_id, exc)

    def _evaluate_guard(self, frame: np.ndarray, detections: List[DetectionResult]) -> None:
        """Guard mode: while armed, alert on any person and on larger movement."""
        try:
            status = guard_service.status()
        except Exception as exc:
            logger.warning("Guard status unavailable (%s): %s", self.state.camera_id, exc)
            return

        now = time.monotonic()
        epoch = guard_service.rearm_epoch()
        if epoch != self._guard_epoch:
            self._guard_epoch = epoch
            self.guard_rule.clear_cooldowns()  # operator acknowledged: alarm again on the next sighting
        if not status["active"]:
            if self._guard_armed_at is not None:
                self._guard_armed_at = None
                self.guard_rule.reset()
                self.motion_detector.reset()
            return

        config = status["config"]
        if self._guard_armed_at is None:
            self._guard_armed_at = now
            self.guard_rule.reset()
            self.motion_detector.reset()
            logger.info("Guard mode armed on %s (%s)", self.state.camera_id, status["reason"])

        motion_boxes = self.motion_detector.detect(frame) if config["detect_motion"] else []
        if now - self._guard_armed_at < settings.GUARD_WARMUP_SECONDS:
            return  # let the background model settle first

        persons = [d for d in detections if d.class_name == "person"] if config["detect_people"] else []
        for alert in self.guard_rule.check(now, [d.bbox for d in persons], motion_boxes):
            extra = {
                "guard_reason": status["reason"],
                "duration_seconds": round(alert.duration, 1),
            }
            if alert.kind == "person":
                self._fire_event(
                    event_type="GUARD_PERSON",
                    severity="CRITICAL",
                    description="Person detected while Guard mode is on",
                    frame=frame,
                    detections=list(detections),
                    detection=persons[0] if persons else None,
                    extra=extra,
                )
                continue

            near = self._object_near_motion(alert.box, detections) if alert.box else None
            description = "Movement detected while Guard mode is on"
            if near:
                description += f" (near a {near})"
            shown = list(detections)
            if alert.box:
                shown.append(DetectionResult("motion", 1.0, list(alert.box)))
                extra["motion_box"] = [round(v) for v in alert.box]
            self._fire_event(
                event_type="GUARD_MOTION",
                severity="HIGH",
                description=description,
                frame=frame,
                detections=shown,
                extra=extra,
            )

    def _maybe_check_fire(self, frame: np.ndarray, detections: List[DetectionResult]) -> None:
        """Run the fire/smoke model at most once per FIRE_CHECK_INTERVAL seconds."""
        if self.fire_detector is None:
            return
        now = time.monotonic()
        if now - self._last_fire_check < settings.FIRE_CHECK_INTERVAL:
            return
        self._last_fire_check = now

        try:
            fire_detections = self.fire_detector.detect(frame)
        except Exception as exc:
            logger.error("Fire detection error (%s): %s", self.state.camera_id, exc, exc_info=True)
            return

        with self._detection_lock:
            self._fire_detections = fire_detections
            self._fire_detections_at = now

        h, w = frame.shape[:2]
        rule_input, _ = split_screen_fire(fire_detections)
        for alert in self.fire_rule.check(
            rule_input,
            w,
            h,
            now=now,
            camera_id=self.state.camera_id,
        ):
            is_fire = alert.kind == "fire"
            screen_device = (
                self._screen_device_for_fire(alert.detection, detections)
                if is_fire else None
            )
            if is_fire and screen_device is None and getattr(alert.detection, "from_screen_model", False):
                # The fire model itself says this is fire on a screen (its screen_fire class).
                screen_device = DetectionResult(
                    class_name="screen (model)",
                    confidence=alert.detection.confidence,
                    bbox=list(alert.detection.bbox),
                )
            if is_fire and screen_device is None and self.screen_detector is not None:
                try:
                    found_screen = self.screen_detector.screen_around(frame, alert.detection.bbox)
                except Exception as exc:
                    logger.warning("Screen detector error (%s): %s", self.state.camera_id, exc)
                    found_screen = None
                if found_screen is not None:
                    screen_device = DetectionResult(
                        class_name=f"screen ({found_screen.class_name})",
                        confidence=found_screen.confidence,
                        bbox=list(found_screen.bbox),
                    )
            if is_fire and screen_device is None:
                screen_device = self._screen_device_from_fire_crop(frame, alert.detection)
            if (
                is_fire
                and screen_device is None
                and settings.SCREEN_BEZEL_CHECK_ENABLED
                and looks_like_screen_bezel(frame, alert.detection.bbox)
            ):
                # The detector did not name a device, but straight bezel edges frame the fire.
                screen_device = DetectionResult(
                    class_name="screen (bezel)",
                    confidence=alert.detection.confidence,
                    bbox=list(alert.detection.bbox),
                )
            if (
                is_fire
                and screen_device is None
                and settings.SCREEN_BIG_CHECK_ENABLED
                and looks_like_big_screen(frame, alert.detection.bbox)
            ):
                screen_device = DetectionResult(
                    class_name="screen (close-up)",
                    confidence=alert.detection.confidence,
                    bbox=list(alert.detection.bbox),
                )
            screen_suspected = screen_device is not None
            if screen_suspected:
                event_type = "SCREEN_FIRE_SUSPECTED"
                severity = "MEDIUM"
                description = "Fire detected probably on some screen, please check it manually."
            elif is_fire:
                event_type = "FIRE"
                severity = "CRITICAL"
                description = (
                    f"Fire confirmed: seen in {alert.hits} of the last {alert.window} "
                    f"checks over {alert.duration:.0f}s"
                )
            else:
                event_type = "SMOKE"
                severity = "HIGH"
                description = (
                    f"Smoke confirmed: seen in {alert.hits} of the last {alert.window} "
                    f"checks over {alert.duration:.0f}s"
                )
            extra = {
                "hits": alert.hits,
                "window": alert.window,
                "duration_seconds": round(alert.duration, 1),
                "max_confidence": round(alert.max_confidence, 3),
            }
            if screen_device is not None:
                extra["screen_suspected"] = True
                extra["screen_class"] = screen_device.class_name
            raw_frame_path = save_raw_frame(frame, self.state.camera_id, event_type)
            if raw_frame_path:
                extra["raw_frame"] = raw_frame_path
                extra["frame_size"] = [w, h]
                extra["boxes"] = boxes_from_detections(fire_detections, alert.kind, w, h)
            self._fire_event(
                event_type=event_type,
                severity=severity,
                description=description,
                detection=alert.detection,
                frame=frame,
                detections=list(fire_detections) + list(detections),
                extra=extra,
            )

    def _screen_device_from_fire_crop(
        self,
        frame: np.ndarray,
        fire_detection: DetectionResult,
    ) -> Optional[DetectionResult]:
        frame_height, frame_width = frame.shape[:2]
        fire_x1, fire_y1, fire_x2, fire_y2 = fire_detection.bbox
        fire_width = max(0.0, fire_x2 - fire_x1)
        fire_height = max(0.0, fire_y2 - fire_y1)
        if fire_width == 0 or fire_height == 0:
            return None

        center_x = (fire_x1 + fire_x2) / 2
        center_y = (fire_y1 + fire_y2) / 2
        crop_width = fire_width * settings.SCREEN_CROP_SCALE
        crop_height = fire_height * settings.SCREEN_CROP_SCALE
        left = max(0, int(center_x - crop_width / 2))
        top = max(0, int(center_y - crop_height / 2))
        right = min(frame_width, int(center_x + crop_width / 2))
        bottom = min(frame_height, int(center_y + crop_height / 2))
        if right <= left or bottom <= top:
            return None

        crop_detections = self.detector.detect(
            frame[top:bottom, left:right],
            confidence_threshold=settings.SCREEN_CROP_CONFIDENCE,
        )
        restored_detections = [
            DetectionResult(
                class_name=detection.class_name,
                confidence=detection.confidence,
                bbox=[
                    detection.bbox[0] + left,
                    detection.bbox[1] + top,
                    detection.bbox[2] + left,
                    detection.bbox[3] + top,
                ],
                track_id=detection.track_id,
                class_id=detection.class_id,
            )
            for detection in crop_detections
        ]
        return self._screen_device_for_fire(fire_detection, restored_detections)

    @staticmethod
    def _screen_device_for_fire(
        fire_detection: DetectionResult,
        detections: List[DetectionResult],
    ) -> Optional[DetectionResult]:
        fire_x1, fire_y1, fire_x2, fire_y2 = fire_detection.bbox
        fire_area = max(0.0, fire_x2 - fire_x1) * max(0.0, fire_y2 - fire_y1)
        if fire_area == 0:
            return None

        for detection in detections:
            class_name = (
                detection.class_name.strip().lower().replace("_", " ").replace("-", " ")
            )
            if class_name not in SCREEN_DEVICE_CLASSES:
                continue
            screen_x1, screen_y1, screen_x2, screen_y2 = detection.bbox
            overlap_width = max(0.0, min(fire_x2, screen_x2) - max(fire_x1, screen_x1))
            overlap_height = max(0.0, min(fire_y2, screen_y2) - max(fire_y1, screen_y1))
            if overlap_width * overlap_height / fire_area >= SCREEN_FIRE_BOX_COVERAGE:
                return detection
        return None

    def _evaluate_rules(
        self,
        frame: np.ndarray,
        detections: List[DetectionResult],
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
    ) -> None:
        """Evaluate all surveillance rules against current detections."""
        h, w = frame.shape[:2]
        w = frame_width or w
        h = frame_height or h
        person_detections = [d for d in detections if d.class_name == "person"]

        for det in person_detections:
            # Zone-specific rules
            for zone in self.state.zones:
                if not zone.get("enabled", True):
                    continue
                zone_rules = zone.get("rules", [])
                coords = zone.get("coordinates", [])

                if "intrusion" in zone_rules:
                    triggered = self.intrusion_rule.check(det, zone["id"], coords, w, h)
                    if triggered:
                        self._fire_event(
                            event_type="INTRUSION",
                            severity="CRITICAL",
                            description=f"Zone entry detected in '{zone['name']}'",
                            detection=det,
                            zone_id=zone["id"],
                            zone_name=zone["name"],
                            frame=frame,
                            detections=detections,
                        )

                if "loitering" in zone_rules:
                    triggered, dwell = self.loitering_rule.check(det)
                    if triggered:
                        self._fire_event(
                            event_type="LOITERING",
                            severity="HIGH",
                            description=f"Prolonged presence detected in '{zone['name']}' ({dwell:.0f}s)",
                            detection=det,
                            zone_id=zone["id"],
                            zone_name=zone["name"],
                            frame=frame,
                            detections=detections,
                            extra={"dwell_seconds": round(dwell, 1)},
                        )

            # Global loitering (no specific zone required)
            if not self.state.zones or not any("loitering" in z.get("rules", []) for z in self.state.zones):
                triggered, dwell = self.loitering_rule.check(det)
                if triggered:
                    self._fire_event(
                        event_type="LOITERING",
                        severity="HIGH",
                        description=f"Prolonged presence detected ({dwell:.0f}s)",
                        detection=det,
                        frame=frame,
                        detections=detections,
                        extra={"dwell_seconds": round(dwell, 1)},
                    )

        # Crowd rule (camera-wide)
        crowd_triggered, person_count = self.crowd_rule.check(detections)
        if crowd_triggered:
            self._fire_event(
                event_type="HIGH_OCCUPANCY",
                severity="MEDIUM",
                description=f"High occupancy: {person_count} persons (threshold: {settings.CROWD_THRESHOLD})",
                frame=frame,
                detections=detections,
                extra={"person_count": person_count, "threshold": settings.CROWD_THRESHOLD},
            )

        # Abandoned object rule (experimental)
        abandoned = self.abandoned_rule.check(detections)
        for det in abandoned:
            self._fire_event(
                event_type="ABANDONED_OBJECT",
                severity="MEDIUM",
                description=f"[Experimental] Unattended {det.class_name} detected",
                detection=det,
                frame=frame,
                detections=detections,
            )

    def _fire_event(
        self,
        event_type: str,
        severity: str,
        description: str,
        frame: np.ndarray,
        detections: List[DetectionResult],
        detection: Optional[DetectionResult] = None,
        zone_id: Optional[int] = None,
        zone_name: Optional[str] = None,
        extra: Optional[dict] = None,
    ) -> None:
        """Capture evidence and schedule an event to be created in the DB."""
        evidence_path = capture_evidence(
            frame=frame,
            camera_id=self.state.camera_id,
            event_type=event_type,
            severity=severity,
            detections=detections,
        )

        event_data = {
            "camera_db_id": self.state.camera_db_id,
            "camera_id": self.state.camera_id,
            "event_type": event_type,
            "severity": severity,
            "description": description,
            "confidence": detection.confidence if detection else None,
            "track_id": detection.track_id if detection else None,
            "zone_id": zone_id,
            "zone_name": zone_name,
            "evidence_path": evidence_path,
            "extra_data": extra or {},
        }

        # Schedule async event creation from the sync thread
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self.event_callback(event_data),
                self._loop,
            )

    def _annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[DetectionResult],
        inference_ms: Optional[float] = None,
        inference_fps: Optional[float] = None,
        display_fps: Optional[float] = None,
        capture_fps: Optional[float] = None,
    ) -> np.ndarray:
        """Draw detection overlays on the frame for streaming."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Draw zone overlays
        for zone in self.state.zones:
            if not zone.get("enabled", True) or not zone.get("coordinates"):
                continue
            try:
                pts = [
                    (int(pt["x"] * w), int(pt["y"] * h))
                    for pt in zone["coordinates"]
                ]
                color_hex = zone.get("color", "#ef4444").lstrip("#")
                r, g, b = tuple(int(color_hex[i:i+2], 16) for i in (0, 2, 4))
                bgr = (b, g, r)
                overlay = annotated.copy()
                cv2.fillPoly(overlay, [np.array(pts, dtype=np.int32)], bgr)
                cv2.addWeighted(overlay, 0.2, annotated, 0.8, 0, annotated)
                cv2.polylines(annotated, [np.array(pts, dtype=np.int32)], True, bgr, 2)
                # Zone label
                if pts:
                    cv2.putText(
                        annotated, zone["name"], pts[0],
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 2
                    )
            except Exception:
                pass

        # Draw detections
        CLASS_COLORS = {
            "person": (50, 220, 100),
            "car": (0, 200, 255),
            "truck": (0, 160, 255),
            "fire": (0, 60, 255),
            "smoke": (170, 170, 170),
            "default": (180, 180, 180),
        }
        for det in detections:
            x1, y1, x2, y2 = [int(c) for c in det.bbox]
            color = CLASS_COLORS.get(det.class_name, CLASS_COLORS["default"])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = det.class_name.upper()
            if det.track_id is not None:
                label += f"  ID:{det.track_id}"
            label += f"  {det.confidence:.0%}"

            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ly = max(y1 - 6, lh + 4)
            cv2.rectangle(annotated, (x1, ly - lh - 4), (x1 + lw + 4, ly + 2), color, -1)
            cv2.putText(annotated, label, (x1 + 2, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

        with self._detection_lock:
            fresh_poses = list(self._poses) if time.monotonic() - self._poses_at < 1.0 else []
        if fresh_poses and settings.POSE_DRAW_OVERLAY:
            draw_poses(annotated, fresh_poses)

        # HUD: camera ID, display FPS, inference duration, and detection count
        fps = self.state.fps if display_fps is None else display_fps
        capture_rate = self.state.capture_fps if capture_fps is None else capture_fps
        inference = self.state.inference_ms if inference_ms is None else inference_ms
        inference_rate = self.state.inference_fps if inference_fps is None else inference_fps
        hud = (
            f"{fps:.1f}fps display  {capture_rate:.1f}fps capture  "
            f"{inference_rate:.1f}fps AI  "
            f"{inference:.0f}ms inference  {len(detections)} detections"
        )
        cv2.putText(annotated, hud, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        # LIVE indicator
        cv2.circle(annotated, (12, 14), 6, (0, 0, 220), -1)
        cv2.putText(annotated, "LIVE", (22, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return annotated

    def _encode_frame_raw(self, frame: np.ndarray) -> None:
        """Encode a pre-annotated frame to JPEG and store in buffer."""
        try:
            _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, settings.STREAM_JPEG_QUALITY])
            with self._frame_lock:
                self._jpeg_buffer = jpeg.tobytes()
                self._jpeg_sequence += 1
        except Exception as e:
            logger.debug(f"Frame encoding error: {e}")

    def _notify_camera_status(self, status: str) -> None:
        """Fire camera status change event."""
        if self._loop and self._loop.is_running():
            event_data = {
                "camera_db_id": self.state.camera_db_id,
                "camera_id": self.state.camera_id,
                "event_type": "CAMERA_STATUS",
                "status": status,
            }
            asyncio.run_coroutine_threadsafe(
                self.event_callback(event_data),
                self._loop,
            )
