from app.ai.detector.fire_detector import normalize_fire_class, split_screen_fire
from app.ai.detector.yolo_detector import DetectionResult
from app.services.feedback_dataset import is_screen_sample, screen_label_lines


def test_class_names():
    assert normalize_fire_class("screen_fire") == "screen_fire"
    assert normalize_fire_class("fake_fire") == "screen_fire"
    assert normalize_fire_class("Fire") == "fire"
    assert normalize_fire_class("smoke") == "smoke"


def det(name, conf, box):
    return DetectionResult(name, conf, box)


def test_model_without_screen_class_is_unchanged():
    dets = [det("fire", 0.8, [0, 0, 10, 10])]
    out, n = split_screen_fire(dets)
    assert out == dets and n == 0


def test_screen_box_becomes_marked_fire_and_overlapping_fire_dropped():
    dets = [det("fire", 0.6, [0, 0, 100, 100]), det("screen_fire", 0.7, [5, 5, 100, 100]), det("smoke", 0.5, [200, 200, 300, 300])]
    out, n = split_screen_fire(dets)
    assert n == 1
    kinds = [(d.class_name, getattr(d, "from_screen_model", False)) for d in out]
    assert ("fire", True) in kinds and ("fire", False) not in kinds and ("smoke", False) in kinds


def test_stronger_fire_than_screen_is_kept():
    dets = [det("fire", 0.95, [0, 0, 100, 100]), det("screen_fire", 0.4, [0, 0, 100, 100])]
    out, _ = split_screen_fire(dets)
    assert sum(1 for d in out if not getattr(d, "from_screen_model", False) and d.class_name == "fire") == 1


BOX = {"class": "fire", "confidence": 0.7, "xyxy_norm": [0.2, 0.2, 0.6, 0.6]}


def test_which_samples_become_screen_fire():
    assert is_screen_sample({"event_type": "SCREEN_FIRE_SUSPECTED", "answer": "correct"})
    assert not is_screen_sample({"event_type": "SCREEN_FIRE_SUSPECTED", "answer": "false_alarm"})
    assert is_screen_sample({"event_type": "FIRE", "answer": "false_alarm", "note": "phone"})
    assert not is_screen_sample({"event_type": "FIRE", "answer": "false_alarm", "note": "red shirt"})
    assert not is_screen_sample({"event_type": "FIRE", "answer": "correct", "note": "phone"})


def test_screen_labels_use_class_2():
    lines = screen_label_lines({"boxes": [BOX]})
    assert len(lines) == 1 and lines[0].startswith("2 ")
