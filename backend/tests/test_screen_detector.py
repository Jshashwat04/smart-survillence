import numpy as np

from app.ai.detector.screen_detector import ScreenDetector, box_center_inside
from app.ai.detector.yolo_detector import DetectionResult


def test_missing_weights_disable_once(tmp_path):
    det = ScreenDetector(str(tmp_path / "none.pt"))
    frame = np.zeros((120, 160, 3), np.uint8)
    assert det.detect(frame) == []
    assert det.screen_around(frame, [10, 10, 20, 20]) is None
    assert not det.is_loaded and "not found" in det.disabled_reason


def test_box_center_inside():
    assert box_center_inside([40, 40, 60, 60], [0, 0, 100, 100])
    assert not box_center_inside([140, 40, 160, 60], [0, 0, 100, 100])


def test_zoomed_second_look_maps_box_back_to_frame(tmp_path):
    det = ScreenDetector(str(tmp_path / "x.pt"))

    def fake_detect(image):
        # Nothing on the full frame; a screen only in the zoomed crop (crop is smaller than the frame)
        if image.shape[1] >= 640:
            return []
        return [DetectionResult("phone", 0.7, [0, 0, image.shape[1], image.shape[0]])]

    det.detect = fake_detect  # type: ignore[assignment]
    frame = np.zeros((480, 640, 3), np.uint8)
    found = det.screen_around(frame, [300, 200, 340, 240])
    assert found is not None and found.class_name == "phone"
    # the box is back in full-frame coordinates and still contains the fire
    assert found.bbox[0] > 100 and found.bbox[2] < 540
    assert found.bbox[0] <= 300 and found.bbox[2] >= 340


def test_screen_around_picks_most_confident_containing_box(tmp_path):
    det = ScreenDetector(str(tmp_path / "x.pt"))
    boxes = [
        DetectionResult("laptop", 0.4, [0, 0, 100, 100]),
        DetectionResult("phone", 0.8, [10, 10, 90, 90]),
        DetectionResult("tv", 0.9, [200, 200, 300, 300]),  # does not contain the fire
    ]
    det.detect = lambda frame: boxes  # type: ignore[assignment]
    found = det.screen_around(np.zeros((10, 10, 3), np.uint8), [40, 40, 60, 60])
    assert found is not None and found.class_name == "phone"
