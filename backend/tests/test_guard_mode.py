from datetime import datetime
from types import SimpleNamespace

import numpy as np

from app.ai.detector.motion_detector import MotionDetector
from app.ai.detector.yolo_detector import DetectionResult
from app.ai.pipeline.surveillance_pipeline import SurveillancePipeline
from app.ai.rules.guard_rule import GuardRule
from app.services import guard_service as guard_module
from app.services.guard_service import GuardConfig, GuardService, in_schedule

# 2026-12-07 is a Monday
MON = lambda h, m=0: datetime(2026, 12, 7, h, m)
TUE = lambda h, m=0: datetime(2026, 12, 8, h, m)
SAT = lambda h, m=0: datetime(2026, 12, 12, h, m)


# -- schedule ------------------------------------------------------------------------

def test_same_day_window_respects_days_and_hours():
    config = GuardConfig(schedule_enabled=True, days=[0, 1], start="09:00", end="17:00")
    assert in_schedule(config, MON(10)) and not in_schedule(config, MON(17))
    assert not in_schedule(config, MON(8, 59)) and not in_schedule(config, SAT(10))


def test_overnight_window_belongs_to_the_day_it_starts_on():
    config = GuardConfig(schedule_enabled=True, days=[0], start="22:00", end="06:00")  # Monday nights
    assert in_schedule(config, MON(23))      # Monday evening
    assert in_schedule(config, TUE(5, 30))   # ...runs into Tuesday morning
    assert not in_schedule(config, TUE(23))  # Tuesday is not selected
    assert not in_schedule(config, MON(5))   # Monday morning belongs to Sunday's night


def test_status_manual_beats_schedule_and_off_means_inactive():
    service = GuardService()
    service._loaded = True
    service._config = GuardConfig(enabled=True)
    assert service.status(MON(12))["reason"] == "manual"
    service._config = GuardConfig(schedule_enabled=True, days=[0], start="00:00", end="23:59")
    assert service.status(MON(12))["reason"] == "schedule"
    assert service.status(SAT(12)) ["active"] is False
    service._config = GuardConfig()
    assert service.is_active(MON(12)) is False


def test_config_rejects_bad_times_and_days():
    import pytest
    with pytest.raises(ValueError):
        GuardConfig(start="25:00")
    with pytest.raises(ValueError):
        GuardConfig(days=[7])


# -- timing rule ---------------------------------------------------------------------

PERSON = [(10, 10, 50, 90)]


def test_person_must_be_seen_for_the_required_seconds():
    rule = GuardRule(person_seconds=2.0, cooldown=30.0)
    assert rule.check(0.0, PERSON, []) == []
    assert rule.check(1.0, PERSON, []) == []
    alerts = rule.check(2.1, PERSON, [])
    assert [a.kind for a in alerts] == ["person"]
    assert rule.check(5.0, PERSON, []) == []          # inside the cooldown
    for t in range(6, 33):                            # person stays; cooldown runs out at t=32.1
        alerts = rule.check(float(t), PERSON, [])
    assert alerts == []
    assert [a.kind for a in rule.check(33.0, PERSON, [])] == ["person"]


def test_short_gap_does_not_restart_but_long_gap_does():
    rule = GuardRule(person_seconds=2.0, gap_seconds=1.5, cooldown=0)
    rule.check(0.0, PERSON, [])
    rule.check(1.0, [], [])                            # brief miss
    rule.check(1.4, PERSON, [])                        # back within the gap
    assert rule.check(2.2, PERSON, []) != []           # still counts from t=0
    rule2 = GuardRule(person_seconds=2.0, gap_seconds=1.5, cooldown=0)
    rule2.check(0.0, PERSON, [])
    rule2.check(1.0, [], [])
    rule2.check(3.0, [], [])                           # gone long enough to reset
    assert rule2.check(3.5, PERSON, []) == []


def test_movement_that_is_just_a_person_does_not_raise_a_second_alarm():
    rule = GuardRule(motion_seconds=1.0, cooldown=0)
    inside = (20, 20, 40, 80)
    rule.check(0.0, PERSON, [inside])
    assert [a.kind for a in rule.check(1.2, PERSON, [inside]) if a.kind == "motion"] == []
    chair = (200, 100, 260, 160)
    rule.check(2.0, PERSON, [chair])
    motion = [a for a in rule.check(3.2, PERSON, [chair]) if a.kind == "motion"]
    assert len(motion) == 1 and motion[0].box == chair


# -- movement detector -----------------------------------------------------------------

def _scene(box=None, size=(240, 320)):
    rng = np.random.default_rng(1)
    frame = np.full((*size, 3), 110, dtype=np.uint8)
    frame += rng.integers(0, 3, frame.shape, dtype=np.uint8)
    if box:
        x1, y1, x2, y2 = box
        frame[y1:y2, x1:x2] = 230
    return frame


def _settled_detector(**kwargs):
    detector = MotionDetector(**kwargs)
    for _ in range(20):
        detector.detect(_scene())
    return detector


def test_large_moving_object_is_found_and_background_is_quiet():
    detector = _settled_detector()
    assert detector.detect(_scene()) == []
    boxes = detector.detect(_scene((100, 80, 180, 160)))
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]
    assert x1 < 120 and y1 < 100 and x2 > 160 and y2 > 140


def test_tiny_movement_like_an_insect_is_ignored():
    detector = _settled_detector()
    assert detector.detect(_scene((150, 120, 154, 124))) == []


def test_lights_switching_is_not_movement():
    detector = _settled_detector()
    brighter = np.clip(_scene().astype(int) + 90, 0, 255).astype(np.uint8)
    assert detector.detect(brighter) == []


# -- pipeline wiring -------------------------------------------------------------------

def _pipeline():
    return SurveillancePipeline(
        camera_db_id=4, camera_id="CAM-04", source="0", zones=[],
        detector=SimpleNamespace(), event_callback=None, tracking_enabled=False,
    )


def test_guard_pipeline_raises_person_alert_only_while_active(monkeypatch):
    pipeline = _pipeline()
    pipeline.guard_rule = GuardRule(person_seconds=1.0, cooldown=30)
    pipeline.motion_detector = SimpleNamespace(detect=lambda frame: [], reset=lambda: None)
    events = []
    monkeypatch.setattr(pipeline, "_fire_event", lambda **kwargs: events.append(kwargs))
    monkeypatch.setattr("app.ai.pipeline.surveillance_pipeline.settings.GUARD_WARMUP_SECONDS", 0.0)
    state = {"active": False}
    monkeypatch.setattr(
        guard_module.guard_service, "status",
        lambda now=None: {"active": state["active"], "reason": "manual",
                          "config": GuardConfig(detect_people=True, detect_motion=True).model_dump()},
    )
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    person = DetectionResult("person", 0.9, [5, 5, 30, 45])

    import time as real_time
    clock = {"t": 100.0}
    monkeypatch.setattr("app.ai.pipeline.surveillance_pipeline.time.monotonic", lambda: clock["t"])

    for _ in range(3):  # guard off: nothing happens however long a person stays
        pipeline._evaluate_guard(frame, [person]); clock["t"] += 1.0
    assert events == []

    state["active"] = True
    for _ in range(4):
        pipeline._evaluate_guard(frame, [person]); clock["t"] += 1.0
    assert [e["event_type"] for e in events] == ["GUARD_PERSON"]
    assert events[0]["severity"] == "CRITICAL"


def test_guard_motion_alert_names_the_object_it_overlaps(monkeypatch):
    pipeline = _pipeline()
    pipeline.guard_rule = GuardRule(motion_seconds=0.5, cooldown=30)
    chair_box = (50.0, 20.0, 90.0, 60.0)
    pipeline.motion_detector = SimpleNamespace(detect=lambda frame: [chair_box], reset=lambda: None)
    events = []
    monkeypatch.setattr(pipeline, "_fire_event", lambda **kwargs: events.append(kwargs))
    monkeypatch.setattr("app.ai.pipeline.surveillance_pipeline.settings.GUARD_WARMUP_SECONDS", 0.0)
    monkeypatch.setattr(
        guard_module.guard_service, "status",
        lambda now=None: {"active": True, "reason": "schedule", "config": GuardConfig().model_dump()},
    )
    clock = {"t": 10.0}
    monkeypatch.setattr("app.ai.pipeline.surveillance_pipeline.time.monotonic", lambda: clock["t"])
    frame = np.zeros((100, 160, 3), dtype=np.uint8)
    chair = DetectionResult("chair", 0.8, [40, 10, 100, 70])
    for _ in range(3):
        pipeline._evaluate_guard(frame, [chair]); clock["t"] += 0.5
    assert [e["event_type"] for e in events] == ["GUARD_MOTION"]
    assert "chair" in events[0]["description"]


# -- first-sighting alarms, Acknowledge re-arm, fast guard thread -------------------------

def test_default_settings_alarm_on_the_first_sighting():
    from app.core.config import settings
    assert settings.GUARD_PERSON_SECONDS == 0 and settings.GUARD_MOTION_SECONDS == 0
    rule = GuardRule(person_seconds=settings.GUARD_PERSON_SECONDS, motion_seconds=settings.GUARD_MOTION_SECONDS)
    alerts = rule.check(5.0, PERSON, [(200, 100, 260, 160)])
    assert sorted(a.kind for a in alerts) == ["motion", "person"]


def test_acknowledge_clears_the_hold_off_so_next_sighting_alarms():
    rule = GuardRule(person_seconds=0, cooldown=30)
    assert [a.kind for a in rule.check(0.0, PERSON, [])] == ["person"]
    assert rule.check(1.0, PERSON, []) == []               # held back for 30 s
    rule.clear_cooldowns()                                  # operator pressed Acknowledge
    assert [a.kind for a in rule.check(1.2, PERSON, [])] == ["person"]


def test_pipeline_clears_its_hold_off_when_guard_is_acknowledged(monkeypatch):
    pipeline = _pipeline()
    pipeline.guard_rule = GuardRule(person_seconds=0, cooldown=30)
    pipeline.motion_detector = SimpleNamespace(detect=lambda frame: [], reset=lambda: None)
    events = []
    monkeypatch.setattr(pipeline, "_fire_event", lambda **kwargs: events.append(kwargs))
    monkeypatch.setattr("app.ai.pipeline.surveillance_pipeline.settings.GUARD_WARMUP_SECONDS", 0.0)
    monkeypatch.setattr(
        guard_module.guard_service, "status",
        lambda now=None: {"active": True, "reason": "manual", "config": GuardConfig().model_dump()},
    )
    clock = {"t": 50.0}
    monkeypatch.setattr("app.ai.pipeline.surveillance_pipeline.time.monotonic", lambda: clock["t"])
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    person = DetectionResult("person", 0.9, [5, 5, 30, 45])

    pipeline._evaluate_guard(frame, [person]); clock["t"] += 1.0
    pipeline._evaluate_guard(frame, [person]); clock["t"] += 1.0
    assert len(events) == 1                                  # second look is inside the hold-off

    guard_module.guard_service.rearm()                       # Acknowledge pressed
    pipeline._evaluate_guard(frame, [person])
    assert len(events) == 2                                  # alarms again immediately


def test_acknowledge_endpoint_bumps_the_rearm_counter():
    from app.api.guard import acknowledge_guard
    before = guard_module.guard_service.rearm_epoch()
    result = acknowledge_guard(None)
    assert result["rearmed"] is True and guard_module.guard_service.rearm_epoch() == before + 1


def test_guard_thread_checks_every_new_camera_frame_and_stops_cleanly():
    pipeline = _pipeline()
    seen = []

    class FakeCamera:
        error_message = None
        def __init__(self):
            self.sequence = 0
        def get_latest_frame(self):
            self.sequence += 1
            return self.sequence, np.zeros((48, 64, 3), dtype=np.uint8)

    def record(frame, detections):
        seen.append(len(seen))
        if len(seen) == 3:
            pipeline._stop_event.set()

    pipeline._evaluate_guard = record
    pipeline._guard_loop(FakeCamera())
    assert len(seen) == 3


def test_stale_model_detections_are_not_used_by_the_guard_thread(monkeypatch):
    pipeline = _pipeline()
    pipeline.state.current_detections = [DetectionResult("person", 0.9, [1, 1, 5, 5])]
    monkeypatch.setattr("app.ai.pipeline.surveillance_pipeline.time.monotonic", lambda: 100.0)
    pipeline._detection_results_at = 99.8
    assert len(pipeline._fresh_detections()) == 1
    pipeline._detection_results_at = 98.0
    assert pipeline._fresh_detections() == []
