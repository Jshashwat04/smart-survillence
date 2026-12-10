import asyncio
import threading
import time

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai.detector import fire_detector as fire_detector_module
from app.ai.detector.fire_detector import FireDetector, normalize_fire_class
from app.ai.detector.yolo_detector import DetectionResult
from app.ai.pipeline import surveillance_pipeline as pipeline_module
from app.ai.pipeline.surveillance_pipeline import SurveillancePipeline
from app.ai.rules.fire_rule import FireRule, KindParams


def fire_box(kind="fire", conf=0.8, bbox=(100, 100, 300, 300)):
    return DetectionResult(kind, conf, list(bbox), class_id=0)


# ── FireRule: temporal debouncing ─────────────────────────────────────────────

def make_rule(**kwargs):
    defaults = dict(
        fire=KindParams(window=5, min_hits=3, min_seconds=2.0),
        smoke=KindParams(window=8, min_hits=5, min_seconds=5.0),
        min_area_fraction=0.0005,
        cooldown=60.0,
    )
    defaults.update(kwargs)
    return FireRule(**defaults)


def test_single_detection_does_not_confirm():
    rule = make_rule()
    assert rule.check([fire_box()], 640, 480, now=0.0) == []
    assert rule.check([], 640, 480, now=1.0) == []
    assert rule.check([], 640, 480, now=2.0) == []


def test_fire_confirms_after_enough_hits_over_enough_time():
    rule = make_rule()
    assert rule.check([fire_box()], 640, 480, now=0.0) == []
    assert rule.check([fire_box()], 640, 480, now=1.0) == []  # 2 hits, only 1s
    alerts = rule.check([fire_box()], 640, 480, now=2.0)      # 3 hits over 2s
    assert len(alerts) == 1
    assert alerts[0].kind == "fire"
    assert alerts[0].hits == 3
    assert alerts[0].duration == 2.0


def test_hits_clustered_in_a_burst_do_not_confirm():
    rule = make_rule()
    for t in (0.0, 0.2, 0.4):  # 3 hits but only 0.4s apart
        assert rule.check([fire_box()], 640, 480, now=t) == []


def test_intermittent_flicker_never_fills_the_window():
    rule = make_rule()
    # hit, miss, miss, miss, miss, hit, ... never 3 hits in any 5-check window
    pattern = [True, False, False, False, False, True, False, False, False, False]
    for i, hit in enumerate(pattern):
        dets = [fire_box()] if hit else []
        assert rule.check(dets, 640, 480, now=float(i)) == []


def test_cooldown_blocks_repeat_then_allows_after_it_expires():
    rule = make_rule(cooldown=60.0)
    for t in (0.0, 1.0):
        rule.check([fire_box()], 640, 480, now=t)
    assert len(rule.check([fire_box()], 640, 480, now=2.0)) == 1
    for t in (3.0, 4.0, 5.0, 30.0):
        assert rule.check([fire_box()], 640, 480, now=t) == []
    # after the cooldown the same ongoing fire can alert again
    assert len(rule.check([fire_box()], 640, 480, now=62.5)) == 1


def test_tiny_boxes_are_ignored():
    rule = make_rule(min_area_fraction=0.01)
    tiny = fire_box(bbox=(10, 10, 20, 20))  # 100 px of 307200 px frame
    for t in (0.0, 1.0, 2.0, 3.0):
        assert rule.check([tiny], 640, 480, now=t) == []


def test_smoke_needs_more_evidence_than_fire():
    rule = make_rule()
    smoke = fire_box("smoke")
    results = [rule.check([smoke], 640, 480, now=float(t)) for t in range(0, 4)]
    assert all(r == [] for r in results)  # 4 hits over 3s is not enough for smoke
    assert rule.check([smoke], 640, 480, now=4.0) == []  # 5 hits but only 4s
    alerts = rule.check([smoke], 640, 480, now=5.0)      # 6 hits over 5s
    assert [a.kind for a in alerts] == ["smoke"]


def test_smoke_confidence_gate_does_not_reduce_fire_sensitivity():
    rule = make_rule(confidence_thresholds={"fire": 0.4, "smoke": 0.7})
    fire = fire_box("fire", conf=0.41)
    smoke = fire_box("smoke", conf=0.69)

    results = [
        rule.check([fire, smoke], 640, 480, now=float(t))
        for t in range(3)
    ]

    assert [alert.kind for alert in results[-1]] == ["fire"]


def test_fire_and_smoke_are_tracked_independently():
    rule = make_rule()
    for t in (0.0, 1.0):
        rule.check([fire_box("fire"), fire_box("smoke")], 640, 480, now=t)
    alerts = rule.check([fire_box("fire"), fire_box("smoke")], 640, 480, now=2.0)
    assert [a.kind for a in alerts] == ["fire"]  # smoke still needs more time


def test_fire_diagnostics_report_live_confirmation_progress(caplog):
    caplog.set_level("INFO", logger="sentinelai.rules.fire")
    rule = FireRule(diagnostics=True)

    rule.check([fire_box(conf=0.72)], 640, 480, now=0.0, camera_id="CAM-04")

    assert "Fire check camera=CAM-04 kind=fire raw_conf=0.72" in caplog.text
    assert "hits=1/5 required_hits=3" in caplog.text
    assert "eligible=False" in caplog.text


# ── Class-name normalization and the detector wrapper ─────────────────────────

def test_normalize_fire_class_names():
    assert normalize_fire_class("fire") == "fire"
    assert normalize_fire_class("Fire") == "fire"
    assert normalize_fire_class("flame") == "fire"
    assert normalize_fire_class("Smoke") == "smoke"
    assert normalize_fire_class("smoke_cloud") == "smoke"
    assert normalize_fire_class("person") is None
    assert normalize_fire_class("0") is None


class FakeInnerDetector:
    created = 0

    def __init__(self, **kwargs):
        FakeInnerDetector.created += 1
        self.is_loaded = False
        self.load_error = None
        self.load_calls = 0

    def load_model(self):
        self.load_calls += 1
        self.is_loaded = True
        return True

    def detect(self, frame, confidence_threshold=None):
        return [
            DetectionResult("Fire", 0.9, [1, 1, 50, 50], class_id=0),
            DetectionResult("person", 0.9, [1, 1, 50, 50], class_id=2),
            DetectionResult("Smoke", 0.5, [10, 10, 90, 90], class_id=1),
        ]


def test_fire_detector_keeps_only_fire_and_smoke(monkeypatch, tmp_path):
    weights = tmp_path / "fire.pt"
    weights.write_bytes(b"x")
    monkeypatch.setattr(fire_detector_module, "YOLODetector", FakeInnerDetector)
    detector = FireDetector(str(weights))
    found = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert sorted(d.class_name for d in found) == ["fire", "smoke"]
    assert all(d.track_id is None for d in found)


def test_missing_weights_disable_detector_quietly(monkeypatch, tmp_path):
    monkeypatch.setattr(fire_detector_module, "YOLODetector", FakeInnerDetector)
    detector = FireDetector(str(tmp_path / "does_not_exist.pt"))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert detector.detect(frame) == []
    assert detector.detect(frame) == []
    assert detector.is_loaded is False
    assert "not found" in (detector.disabled_reason or "")
    assert detector._inner.load_calls == 0  # never tried to load missing weights


# ── Pipeline integration ──────────────────────────────────────────────────────

class FakeCamera:
    def __init__(self, source):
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


class NoObjectsDetector:
    def detect(self, frame, confidence_threshold=None):
        return []


class AlwaysFireDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame, confidence_threshold=None):
        self.calls += 1
        return [fire_box("fire", 0.9, (10, 10, 40, 40))]


def test_pipeline_raises_one_fire_event_even_when_nothing_else_is_detected(monkeypatch):
    settings = pipeline_module.settings
    monkeypatch.setattr(settings, "FIRE_CHECK_INTERVAL", 0.05)
    monkeypatch.setattr(settings, "FIRE_WINDOW", 3)
    monkeypatch.setattr(settings, "FIRE_MIN_HITS", 2)
    monkeypatch.setattr(settings, "FIRE_MIN_SECONDS", 0.1)
    monkeypatch.setattr(settings, "FIRE_EVENT_COOLDOWN", 60)
    monkeypatch.setattr(pipeline_module, "Camera", FakeCamera)
    monkeypatch.setattr(pipeline_module, "capture_evidence", lambda **kwargs: "evidence/fire.jpg")

    events = []

    async def collect(event_data):
        events.append(event_data)

    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    fire = AlwaysFireDetector()
    pipeline = SurveillancePipeline(
        camera_db_id=4,
        camera_id="CAM-04",
        source="0",
        zones=[],
        detector=NoObjectsDetector(),
        event_callback=collect,
        tracking_enabled=False,
        fire_detector=fire,
    )
    try:
        pipeline.start(loop)
        deadline = time.time() + 3
        while time.time() < deadline and not [e for e in events if e["event_type"] == "FIRE"]:
            time.sleep(0.02)
        time.sleep(0.4)  # let more checks run; the cooldown must stop duplicates
    finally:
        pipeline.stop()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=2)
        loop.close()

    fire_events = [e for e in events if e["event_type"] == "FIRE"]
    assert fire.calls >= 3
    assert len(fire_events) == 1
    event = fire_events[0]
    assert event["severity"] == "CRITICAL"
    assert event["camera_id"] == "CAM-04"
    assert event["evidence_path"] == "evidence/fire.jpg"
    assert event["extra_data"]["hits"] >= 2
    assert pipeline.get_jpeg_frame() is not None


def test_pipeline_without_a_fire_detector_still_works(monkeypatch):
    monkeypatch.setattr(pipeline_module, "Camera", FakeCamera)
    pipeline = SurveillancePipeline(
        camera_db_id=4, camera_id="CAM-04", source="0", zones=[],
        detector=NoObjectsDetector(), event_callback=None, tracking_enabled=False,
    )
    loop = asyncio.new_event_loop()
    try:
        pipeline.start(loop)
        time.sleep(0.2)
        assert pipeline.get_jpeg_frame() is not None
    finally:
        pipeline.stop()
        loop.close()


def test_fire_inside_detected_screen_becomes_review_warning(monkeypatch):
    pipeline = SurveillancePipeline(
        camera_db_id=4,
        camera_id="CAM-04",
        source="0",
        zones=[],
        detector=NoObjectsDetector(),
        event_callback=None,
        tracking_enabled=False,
        fire_detector=AlwaysFireDetector(),
    )
    pipeline.fire_rule = make_rule(
        fire=KindParams(window=1, min_hits=1, min_seconds=0.0),
        min_area_fraction=0.0,
    )
    screen = DetectionResult("cell phone", 0.92, [5, 5, 45, 45])
    captured_events = []
    monkeypatch.setattr(
        pipeline,
        "_fire_event",
        lambda **event: captured_events.append(event),
    )

    pipeline._maybe_check_fire(np.zeros((48, 64, 3), dtype=np.uint8), [screen])

    assert len(captured_events) == 1
    event = captured_events[0]
    assert event["event_type"] == "SCREEN_FIRE_SUSPECTED"
    assert event["severity"] == "MEDIUM"
    assert event["description"] == (
        "Fire detected probably on some screen, please check it manually."
    )
    assert event["extra"]["screen_class"] == "cell phone"


def test_screen_fire_classification_requires_fire_box_inside_screen():
    fire = fire_box(bbox=(10, 10, 30, 30))
    phone = DetectionResult("cell phone", 0.9, [5, 5, 35, 35])
    phone_misclassified_as_remote = DetectionResult("remote", 0.9, [5, 5, 35, 35])
    person = DetectionResult("person", 0.9, [0, 0, 40, 40])
    partial_screen = DetectionResult("laptop", 0.9, [20, 20, 40, 40])

    assert SurveillancePipeline._screen_device_for_fire(fire, [phone]) is phone
    assert SurveillancePipeline._screen_device_for_fire(
        fire, [phone_misclassified_as_remote]
    ) is phone_misclassified_as_remote
    assert SurveillancePipeline._screen_device_for_fire(fire, [person]) is None
    assert SurveillancePipeline._screen_device_for_fire(fire, [partial_screen]) is None


def test_fire_crop_finds_screen_missed_by_full_frame_detector():
    class CropScreenDetector:
        def detect(self, frame, confidence_threshold=None):
            height, width = frame.shape[:2]
            return [DetectionResult("cell phone", 0.9, [0, 0, width, height])]

    pipeline = SurveillancePipeline(
        camera_db_id=4,
        camera_id="CAM-04",
        source="0",
        zones=[],
        detector=CropScreenDetector(),
        event_callback=None,
        tracking_enabled=False,
    )
    fire = fire_box(bbox=(20, 20, 30, 30))
    screen = pipeline._screen_device_from_fire_crop(
        np.zeros((100, 100, 3), dtype=np.uint8),
        fire,
    )

    assert screen is not None
    assert screen.class_name == "cell phone"


# ── Event engine: FIRE and SMOKE become stored events and alerts ──────────────

def test_event_engine_stores_fire_and_smoke_events(monkeypatch):
    from app.database.base import Base
    from app.models.event import Event
    from app.models.alert import Alert
    from app.services import event_engine

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    monkeypatch.setattr(event_engine, "SessionLocal", Session)

    broadcasts = []

    async def record(channel, payload):
        broadcasts.append((channel, payload))

    monkeypatch.setattr(event_engine.ws_manager, "broadcast", record)

    async def run():
        fire_id = await event_engine.create_event({
            "camera_id": "CAM-04", "event_type": "FIRE", "severity": "CRITICAL",
            "description": "Fire confirmed", "confidence": 0.9,
            "evidence_path": "x.jpg", "extra_data": {"hits": 3},
        })
        smoke_id = await event_engine.create_event({
            "camera_id": "CAM-04", "event_type": "SMOKE", "severity": "HIGH",
            "description": "Smoke confirmed", "confidence": 0.7,
        })
        screen_fire_id = await event_engine.create_event({
            "camera_id": "CAM-04", "event_type": "SCREEN_FIRE_SUSPECTED",
            "severity": "MEDIUM", "description": "Possible on-screen fire",
        })
        return fire_id, smoke_id, screen_fire_id

    fire_id, smoke_id, screen_fire_id = asyncio.run(run())
    assert fire_id and smoke_id and screen_fire_id

    db = Session()
    try:
        types = sorted(e.event_type for e in db.query(Event).all())
        assert types == ["FIRE", "SCREEN_FIRE_SUSPECTED", "SMOKE"]
        titles = sorted(a.title for a in db.query(Alert).all())
        assert titles == [
            "Fire Detected",
            "Possible On-Screen Fire",
            "Smoke Detected",
        ]
    finally:
        db.close()
    assert any(p["type"] == "new_alert" for _, p in broadcasts)


# -- Screen vs real fire: geometric bezel check --------------------------------

def _scene_with_screen():
    import cv2
    frame = np.full((300, 400, 3), 120, dtype=np.uint8)
    cv2.rectangle(frame, (100, 90), (300, 210), (15, 15, 15), -1)      # dark bezel
    cv2.rectangle(frame, (115, 105), (285, 195), (40, 120, 255), -1)   # bright "fire" picture
    return frame, (125, 112, 275, 188)


def _scene_with_open_flame():
    import cv2
    frame = np.full((300, 400, 3), 120, dtype=np.uint8)
    blob = np.zeros((300, 400), dtype=np.float32)
    cv2.circle(blob, (200, 150), 45, 1.0, -1)
    blob = cv2.GaussianBlur(blob, (0, 0), 18)
    for channel, value in enumerate((30, 120, 255)):
        frame[..., channel] = np.clip(frame[..., channel] * (1 - blob) + value * blob, 0, 255).astype(np.uint8)
    return frame, (160, 105, 240, 195)


def test_bezel_check_flags_fire_picture_framed_by_a_screen():
    from app.ai.pipeline.screen_check import looks_like_screen_bezel
    frame, box = _scene_with_screen()
    assert looks_like_screen_bezel(frame, box) is True


def test_bezel_check_does_not_hide_a_real_flame():
    from app.ai.pipeline.screen_check import looks_like_screen_bezel
    frame, box = _scene_with_open_flame()
    assert looks_like_screen_bezel(frame, box) is False


def test_bezel_check_never_raises_on_bad_input():
    from app.ai.pipeline.screen_check import looks_like_screen_bezel
    assert looks_like_screen_bezel(np.zeros((10, 10, 3), dtype=np.uint8), (0, 0, 5, 5)) is False


def test_starting_a_camera_twice_while_it_opens_keeps_one_pipeline():
    from app.ai.pipeline.pipeline_manager import PipelineManager

    class Starting:
        class state:
            is_running = False
        stopped = False
        def is_alive(self):
            return True
        def stop(self):
            Starting.stopped = True

    manager = PipelineManager.__new__(PipelineManager)
    existing = Starting()
    manager._pipelines = {4: existing}
    manager._detector = object()
    assert manager.start_camera(4, "CAM-04", "0", []) is True
    assert manager._pipelines[4] is existing and Starting.stopped is False
