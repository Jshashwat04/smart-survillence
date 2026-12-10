import asyncio
import threading
import time

import cv2
import numpy as np

from app.ai.pipeline import camera as camera_module
from app.ai.pipeline import surveillance_pipeline as pipeline_module
from app.ai.detector.yolo_detector import DetectionResult
from app.ai.pipeline.camera import Camera
from app.ai.pipeline.surveillance_pipeline import SurveillancePipeline


class FakeCapture:
    def __init__(self):
        self.properties = {}
        self.frame_number = 0
        self.released = False
        self.release_thread_id = None

    def isOpened(self):
        return True

    def set(self, property_id, value):
        self.properties[property_id] = value
        return True

    def read(self):
        if self.released:
            return False, None
        time.sleep(0.002)
        self.frame_number += 1
        return True, np.full((480, 640, 3), self.frame_number % 255, dtype=np.uint8)

    def release(self):
        self.released = True
        self.release_thread_id = threading.get_ident()


def test_camera_keeps_latest_frame_and_releases_capture(monkeypatch):
    capture = FakeCapture()
    open_args = []

    def open_capture(*args):
        open_args.append(args)
        return capture

    monkeypatch.setattr(camera_module.cv2, "VideoCapture", open_capture)
    camera = Camera("0")

    assert camera.start()
    time.sleep(0.03)
    sequence, frame = camera.get_latest_frame()
    camera.stop()

    assert sequence > 1
    assert frame is not None
    assert int(frame[0, 0, 0]) == sequence % 255
    assert capture.properties == {}
    assert camera.capture_fps > 0
    assert open_args[0] == (0,)
    assert capture.released
    assert capture.release_thread_id == camera._thread.ident


class FakeCamera:
    def __init__(self, source):
        self.source = source
        self.error_message = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sequence = 0
        self._frame = None
        self._thread = None

    @property
    def capture_fps(self):
        return 30.0

    def start(self):
        self._thread = threading.Thread(target=self._capture, daemon=True)
        self._thread.start()
        return True

    def get_latest_frame(self):
        with self._lock:
            return self._sequence, self._frame

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)

    def _capture(self):
        while not self._stop.wait(0.005):
            with self._lock:
                self._sequence += 1
                self._frame = np.zeros((48, 64, 3), dtype=np.uint8)


class SlowDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        time.sleep(0.15)
        return []


def test_slow_detector_does_not_block_frame_publishing(monkeypatch):
    monkeypatch.setattr(pipeline_module, "Camera", FakeCamera)
    detector = SlowDetector()
    pipeline = SurveillancePipeline(
        camera_db_id=4,
        camera_id="CAM-04",
        source="0",
        zones=[],
        detector=detector,
        event_callback=None,
        tracking_enabled=False,
    )
    loop = asyncio.new_event_loop()
    try:
        pipeline.start(loop)
        time.sleep(0.45)

        assert detector.calls >= 2
        assert pipeline.state.frame_count > detector.calls * 2
        assert 0 < pipeline.state.inference_fps <= pipeline_module.settings.INFERENCE_FPS + 1
        assert pipeline.state.fps > pipeline.state.inference_fps
        assert pipeline.get_jpeg_frame() is not None
    finally:
        pipeline.stop()
        loop.close()

    assert not pipeline.state.is_running
    assert not pipeline._thread.is_alive()


def test_inference_resize_restores_boxes_to_camera_coordinates(monkeypatch):
    monkeypatch.setattr(pipeline_module.settings, "INFERENCE_WIDTH", 416)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    inference_frame, scale_x, scale_y = SurveillancePipeline._resize_for_inference(frame)
    assert inference_frame.shape[:2] == (234, 416)

    detections = [
        DetectionResult("person", 0.9, [10, 20, 100, 200], class_id=0)
    ]
    restored = SurveillancePipeline._restore_detection_coordinates(
        detections, scale_x, scale_y
    )
    assert restored[0].bbox == [
        10 * (1280 / 416),
        20 * (720 / 234),
        100 * (1280 / 416),
        200 * (720 / 234),
    ]


def test_display_snapshot_expires_detections_older_than_one_second():
    pipeline = SurveillancePipeline(
        camera_db_id=4,
        camera_id="CAM-04",
        source="0",
        zones=[],
        detector=None,
        event_callback=None,
        tracking_enabled=False,
    )
    pipeline.state.current_detections = [
        DetectionResult("person", 0.9, [10, 10, 20, 20], class_id=0)
    ]
    pipeline._detection_results_at = 10.0
    pipeline._fire_detections = [
        DetectionResult("fire", 0.9, [20, 20, 30, 30], class_id=0)
    ]
    pipeline._fire_detections_at = 10.5

    recent, _, _ = pipeline._get_display_snapshot(now=11.4)
    assert [d.class_name for d in recent] == ["fire"]

    stale, _, _ = pipeline._get_display_snapshot(now=11.6)
    assert stale == []


def test_supervision_tracker_assigns_persistent_track_ids():
    pipeline = SurveillancePipeline(
        camera_db_id=4,
        camera_id="CAM-04",
        source="0",
        zones=[],
        detector=None,
        event_callback=None,
        tracking_enabled=True,
    )
    now = time.perf_counter()
    pipeline._detection_times.extend([now - 0.2, now - 0.1, now])
    detections = [
        DetectionResult("person", 0.95, [10, 10, 80, 100], class_id=0)
    ]

    first = pipeline._track_detections(detections)
    second = pipeline._track_detections(detections)

    assert first[0].track_id is not None
    assert second[0].track_id == first[0].track_id
