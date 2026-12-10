"""Body-point (pose) mapping: face, shoulders, elbows, hands, hips, knees, feet for each person.

Optional detector: if the pose weights are missing it logs one warning and stays
disabled; everything else keeps working. Uses the 17 COCO keypoints.
"""
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# (from, to, group) using KEYPOINT_NAMES indices
SKELETON = [
    (0, 1, "face"), (0, 2, "face"), (1, 3, "face"), (2, 4, "face"),
    (5, 6, "torso"), (5, 11, "torso"), (6, 12, "torso"), (11, 12, "torso"),
    (5, 7, "arm"), (7, 9, "arm"), (6, 8, "arm"), (8, 10, "arm"),
    (11, 13, "leg"), (13, 15, "leg"), (12, 14, "leg"), (14, 16, "leg"),
]

# BGR colours per body part group
GROUP_COLORS = {
    "face": (0, 220, 255),
    "torso": (255, 200, 60),
    "arm": (80, 220, 80),
    "leg": (255, 90, 200),
}
POINT_COLOR = (255, 255, 255)
MIN_POINT_CONFIDENCE = 0.4


@dataclass
class PersonPose:
    bbox: List[float]
    confidence: float
    # (17, 3) array of x, y, confidence in frame pixel coordinates
    keypoints: np.ndarray = field(repr=False)

    def point(self, name: str) -> Optional[tuple]:
        """(x, y) of a named body point, or None if it was not seen clearly."""
        x, y, c = self.keypoints[KEYPOINT_NAMES.index(name)]
        return (float(x), float(y)) if c >= MIN_POINT_CONFIDENCE else None


class PoseDetector:
    def __init__(self, model_path: str, confidence_threshold: float = 0.35, inference_width: int = 416):
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.inference_width = inference_width
        self._model = None
        self._lock = threading.Lock()
        self._load_attempted = False
        self._disabled_reason: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def disabled_reason(self) -> Optional[str]:
        return self._disabled_reason

    def load_model(self) -> bool:
        with self._lock:
            if self._model is not None:
                return True
            if self._load_attempted:
                return False
            self._load_attempted = True
            if not self.model_path.exists():
                self._disabled_reason = (
                    f"Pose weights not found at '{self.model_path}'. Body-point mapping is "
                    "inactive until you add them (e.g. yolo26n-pose.pt in the models folder)."
                )
                logger.warning(self._disabled_reason)
                return False
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(self.model_path))
                logger.info("Pose model loaded from %s", self.model_path)
                return True
            except Exception as exc:
                self._disabled_reason = f"Pose model failed to load: {exc}"
                logger.warning(self._disabled_reason)
                return False

    def detect(self, frame: np.ndarray) -> List[PersonPose]:
        if self._model is None and not self.load_model():
            return []
        results = self._model(
            frame, imgsz=self.inference_width, conf=self.confidence_threshold, verbose=False
        )
        poses: List[PersonPose] = []
        for result in results:
            if result.keypoints is None or result.boxes is None:
                continue
            data = result.keypoints.data.cpu().numpy()  # (n, 17, 3)
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            for kp, box, conf in zip(data, boxes, confs):
                if kp.shape[0] != len(KEYPOINT_NAMES):
                    continue
                poses.append(PersonPose([float(v) for v in box], float(conf), kp))
        return poses


def draw_poses(image: np.ndarray, poses: List[PersonPose]) -> None:
    """Draw colour-coded skeletons in place: face yellow, torso blue, arms green, legs pink."""
    for pose in poses:
        kp = pose.keypoints
        for a, b, group in SKELETON:
            if kp[a][2] >= MIN_POINT_CONFIDENCE and kp[b][2] >= MIN_POINT_CONFIDENCE:
                cv2.line(
                    image,
                    (int(kp[a][0]), int(kp[a][1])),
                    (int(kp[b][0]), int(kp[b][1])),
                    GROUP_COLORS[group],
                    2,
                    cv2.LINE_AA,
                )
        for x, y, c in kp:
            if c >= MIN_POINT_CONFIDENCE:
                cv2.circle(image, (int(x), int(y)), 4, POINT_COLOR, -1, cv2.LINE_AA)
                cv2.circle(image, (int(x), int(y)), 4, (0, 0, 0), 1, cv2.LINE_AA)
