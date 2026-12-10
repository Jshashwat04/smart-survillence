"""Camera tamper detection: covered, blurred (defocused/sprayed) or moved/turned camera.

Pure image statistics on a small grayscale copy of the frame, no model needed.
All timing is in seconds (passed in as `now`), so results do not depend on FPS.
"""
from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np

COVERED = "covered"
BLURRED = "blurred"
MOVED = "moved"


@dataclass
class TamperAlert:
    kind: str
    detail: str


class TamperDetector:
    def __init__(
        self,
        hold_seconds: float = 3.0,
        cooldown_seconds: float = 60.0,
        warmup_seconds: float = 5.0,
        sample_interval: float = 0.5,
        work_width: int = 160,
        covered_max_std: float = 10.0,
        covered_max_mean: float = 20.0,
        blur_ratio: float = 0.3,
        blur_min_baseline: float = 3.0,
        shift_fraction: float = 0.06,
        reference_refresh_seconds: float = 30.0,
    ):
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self.warmup_seconds = warmup_seconds
        self.sample_interval = sample_interval
        self.work_width = work_width
        self.covered_max_std = covered_max_std
        self.covered_max_mean = covered_max_mean
        self.blur_ratio = blur_ratio
        self.blur_min_baseline = blur_min_baseline
        self.shift_fraction = shift_fraction
        self.reference_refresh_seconds = reference_refresh_seconds
        self.reset()

    def reset(self) -> None:
        self._started: Optional[float] = None
        self._last_sample = -1e9
        self._since: Dict[str, Optional[float]] = {COVERED: None, BLURRED: None, MOVED: None}
        self._last_alert: Dict[str, float] = {}
        self._sharp_baseline: Optional[float] = None
        self._reference: Optional[np.ndarray] = None
        self._reference_at = 0.0
        self._window: Optional[np.ndarray] = None

    def clear_cooldowns(self) -> None:
        self._last_alert.clear()

    def _small_gray(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = self.work_width / float(w)
        small = cv2.resize(frame, (self.work_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    def _shift_fraction(self, gray: np.ndarray) -> float:
        """How far the scene shifted versus the reference (fraction of width); 0 if unreliable."""
        if self._reference is None or self._reference.shape != gray.shape:
            return 0.0
        if self._window is None or self._window.shape != gray.shape:
            self._window = cv2.createHanningWindow((gray.shape[1], gray.shape[0]), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(
            self._reference.astype(np.float32), gray.astype(np.float32), self._window
        )
        if response < 0.15:
            return 0.0
        return float(np.hypot(dx, dy)) / gray.shape[1]

    def check(self, now: float, frame: np.ndarray) -> Optional[TamperAlert]:
        if self._started is None:
            self._started = now
        if now - self._last_sample < self.sample_interval:
            return None
        self._last_sample = now

        gray = self._small_gray(frame)
        std = float(gray.std())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        mean = float(gray.mean())
        covered = std < self.covered_max_std or mean < self.covered_max_mean
        blurred = (
            not covered
            and self._sharp_baseline is not None
            and self._sharp_baseline >= self.blur_min_baseline
            and sharpness < self._sharp_baseline * self.blur_ratio
        )
        moved = (
            not covered
            and not blurred
            and self._shift_fraction(gray) >= self.shift_fraction
        )

        # Learn what "normal" looks like only while nothing is wrong.
        if not (covered or blurred or moved):
            self._sharp_baseline = (
                sharpness if self._sharp_baseline is None else 0.9 * self._sharp_baseline + 0.1 * sharpness
            )
            if self._reference is None or now - self._reference_at >= self.reference_refresh_seconds:
                self._reference = gray.copy()
                self._reference_at = now

        if now - self._started < self.warmup_seconds:
            return None

        details = {
            COVERED: "Camera view is blocked or almost uniform (covered?)",
            BLURRED: "Camera image became much blurrier (defocused or sprayed?)",
            MOVED: "Camera view shifted (camera moved or turned?)",
        }
        for kind, active in ((COVERED, covered), (BLURRED, blurred), (MOVED, moved)):
            if not active:
                self._since[kind] = None
                continue
            if self._since[kind] is None:
                self._since[kind] = now
            if now - self._since[kind] < self.hold_seconds:
                continue
            if now - self._last_alert.get(kind, -1e9) < self.cooldown_seconds:
                continue
            self._last_alert[kind] = now
            return TamperAlert(kind, details[kind])
        return None
