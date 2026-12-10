import json
import runpy
import sys
from pathlib import Path

import numpy as np

from app.ai.detector.yolo_detector import DetectionResult
from app.core.config import settings
from app.services import feedback_dataset as fd


def _extra(tmp_path, kind="fire"):
    frame = np.full((100, 200, 3), 90, dtype=np.uint8)
    raw = fd.save_raw_frame(frame, "CAM-04", "FIRE")
    boxes = fd.boxes_from_detections(
        [DetectionResult(kind, 0.8, [20, 10, 120, 60]), DetectionResult("smoke", 0.7, [0, 0, 50, 50])],
        kind, 200, 100,
    )
    return {"raw_frame": raw, "frame_size": [200, 100], "boxes": boxes, "max_confidence": 0.8}


def _use_tmp(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "FEEDBACK_DATASET_DIR", str(tmp_path / "ds"))


def test_raw_frame_is_saved_clean_and_boxes_are_normalised(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    extra = _extra(tmp_path)
    assert (tmp_path / "ds" / extra["raw_frame"]).exists()
    assert len(extra["boxes"]) == 1  # only the alert's own kind
    assert extra["boxes"][0]["xyxy_norm"] == [0.1, 0.1, 0.6, 0.6]


def test_correct_fire_alert_becomes_a_positive_yolo_label(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    extra = _extra(tmp_path)
    meta = fd.record_feedback(7, "FIRE", "CAM-04", extra, "correct", " lighter, close ", "admin")
    label = (tmp_path / "ds" / "labels" / f"{meta['stem']}.txt").read_text().split()
    assert label[0] == "1" and [round(float(v), 2) for v in label[1:]] == [0.35, 0.35, 0.5, 0.5]
    assert meta["training_use"] == "positive" and meta["note"] == "lighter, close"


def test_false_alarm_is_an_empty_negative_label(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    extra = _extra(tmp_path)
    meta = fd.record_feedback(8, "FIRE", "CAM-04", extra, "false_alarm", None, "admin")
    assert (tmp_path / "ds" / "labels" / f"{meta['stem']}.txt").read_text() == ""
    assert meta["training_use"] == "negative" and meta["note"] is None


def test_screen_alert_answers_are_inverted(monkeypatch, tmp_path):
    assert fd.decide_training_use("SCREEN_FIRE_SUSPECTED", "correct") == "negative"
    assert fd.decide_training_use("SCREEN_FIRE_SUSPECTED", "false_alarm") == "positive"
    assert fd.decide_training_use("SMOKE", "correct") == "positive"


def test_answering_twice_overwrites_instead_of_duplicating(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    extra = _extra(tmp_path)
    fd.record_feedback(9, "FIRE", "CAM-04", extra, "correct", None, "admin")
    fd.record_feedback(9, "FIRE", "CAM-04", extra, "false_alarm", "changed my mind", "admin")
    metas = list((tmp_path / "ds" / "meta").glob("*.json"))
    assert len(metas) == 1 and json.loads(metas[0].read_text())["answer"] == "false_alarm"


def test_alert_without_saved_frame_is_skipped(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    assert fd.record_feedback(1, "FIRE", "CAM-04", {}, "correct", None, "admin") is None


def test_export_builds_yolo_dataset_with_data_yaml(monkeypatch, tmp_path, capsys):
    _use_tmp(monkeypatch, tmp_path)
    for index in range(6):
        extra = _extra(tmp_path)
        fd.record_feedback(index, "FIRE", "CAM-04", extra, "correct" if index % 2 else "false_alarm", None, "admin")
    script = Path(__file__).resolve().parents[1] / "scripts" / "export_fire_dataset.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--src", str(tmp_path / "ds"), "--val-fraction", "0.5"])
    runpy.run_path(str(script), run_name="__main__")
    out = tmp_path / "ds" / "export"
    assert "names:\n  0: smoke\n  1: fire" in (out / "data.yaml").read_text()
    images = list((out / "images").rglob("*.jpg"))
    labels = list((out / "labels").rglob("*.txt"))
    assert len(images) == 6 and len(labels) == 6
    assert "Exported 6 samples" in capsys.readouterr().out


# -- Missed fire: operator draws a box on a fire the system did not alert on ----

def _captured_stem(frame_value=90):
    frame = np.full((100, 200, 3), frame_value, dtype=np.uint8)
    rel = fd.save_raw_frame(frame, "CAM-04", "missed_fire")
    return Path(rel).stem


def test_missed_fire_box_becomes_a_positive_label(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    stem = _captured_stem()
    meta = fd.record_missed_fire(
        stem, [{"class": "fire", "xyxy_norm": [0.6, 0.5, 0.4, 0.3]}], "lighter", "admin", "CAM-04"
    )
    assert meta["event_type"] == "MISSED_FIRE" and meta["training_use"] == "positive"
    label = (tmp_path / "ds" / "labels" / f"{stem}.txt").read_text().split()
    assert label[0] == "1" and [round(float(v), 2) for v in label[1:]] == [0.5, 0.4, 0.2, 0.2]


def test_missed_fire_rejects_bad_names_and_empty_boxes(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    stem = _captured_stem()
    tiny = [{"class": "fire", "xyxy_norm": [0.5, 0.5, 0.5005, 0.5005]}]
    assert fd.record_missed_fire(stem, tiny, None, "admin", "CAM-04") is None
    ok_box = [{"class": "fire", "xyxy_norm": [0.1, 0.1, 0.5, 0.5]}]
    assert fd.record_missed_fire("../../secret", ok_box, None, "admin", "CAM-04") is None
    assert fd.discard_pending_missed_fire("../../secret") is False


def test_cancel_removes_only_unanswered_missed_fire_captures(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    pending = _captured_stem()
    assert fd.discard_pending_missed_fire(pending) is True
    assert not (tmp_path / "ds" / "raw" / f"{pending}.jpg").exists()

    answered = _captured_stem()
    fd.record_missed_fire(answered, [{"class": "smoke", "xyxy_norm": [0.1, 0.1, 0.5, 0.5]}], None, "admin", "CAM-04")
    assert fd.discard_pending_missed_fire(answered) is False
    assert (tmp_path / "ds" / "raw" / f"{answered}.jpg").exists()


def test_capture_endpoint_freezes_the_current_frame(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from app.api import feedback as feedback_api

    _use_tmp(monkeypatch, tmp_path)
    frame = np.full((48, 64, 3), 77, dtype=np.uint8)
    monkeypatch.setattr(feedback_api.pipeline_manager, "get_raw_frame", lambda camera_id: frame)
    camera = SimpleNamespace(camera_id="CAM-04")
    db = SimpleNamespace(query=lambda *_: SimpleNamespace(filter=lambda *_: SimpleNamespace(first=lambda: camera)))
    result = feedback_api.capture_missed_fire_frame(feedback_api.MissedFireCapture(camera_id=4), db, None)
    assert result["image"].startswith("data:image/jpeg;base64,")
    assert (result["width"], result["height"]) == (64, 48)
    assert fd.is_missed_fire_stem(result["sample"])
