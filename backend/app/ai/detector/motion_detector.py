"""Finds larger movement in a camera frame (people, a moved chair, a falling bottle).

Works on a small greyscale copy with a learning background model, so it is cheap and
does not need to know what the moving thing is. Boxes smaller than the minimum area
(insects, a rat far away, sensor noise) are ignored. A sudden change of most of the
picture (lights switched, auto-exposure) is treated as a lighting change, not movement.
"""
from typing import List, Tuple

import cv2
import numpy as np

Box = Tuple[float, float, float, float]


class MotionDetector:
    def __init__(
        self,
        min_area_fraction: float = 0.004,
        lighting_change_fraction: float = 0.6,
        work_width: int = 160,
        warmup_frames: int = 8,
    ) -> None:
        self.min_area_fraction = min_area_fraction
        self.lighting_change_fraction = lighting_change_fraction
        self.work_width = work_width
        self.warmup_frames = warmup_frames
        self._kernel = np.ones((3, 3), np.uint8)
        self.reset()

    def reset(self) -> None:
        """Forget the background (call when guard mode switches on or the scene changes)."""
        self._subtractor = cv2.createBackgroundSubtractorMOG2(history=150, varThreshold=28, detectShadows=True)
        self._frames_seen = 0

    def detect(self, frame: np.ndarray) -> List[Box]:
        """Boxes (in the frame's own pixel coordinates) around areas that are moving now."""
        height, width = frame.shape[:2]
        scale = self.work_width / float(width)
        small = cv2.resize(frame, (self.work_width, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        mask = self._subtractor.apply(gray, learningRate=0.01)
        self._frames_seen += 1
        if self._frames_seen <= self.warmup_frames:
            return []

        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)  # drop the shadow value (127)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.dilate(mask, self._kernel, iterations=2)

        total = mask.shape[0] * mask.shape[1]
        if cv2.countNonZero(mask) / float(total) > self.lighting_change_fraction:
            self.reset()  # lights changed: relearn instead of raising an alarm
            return []

        min_area = self.min_area_fraction * total
        boxes: List[Box] = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append((x / scale, y / scale, (x + w) / scale, (y + h) / scale))
        return boxes
