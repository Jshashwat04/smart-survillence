import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

logger = logging.getLogger("sentinelai.rules.fire")


@dataclass
class KindParams:
    """Debounce settings for one hazard type."""
    window: int          # how many recent checks to look at
    min_hits: int        # checks in the window that must contain the hazard
    min_seconds: float   # time between first and last hit inside the window


@dataclass
class FireAlert:
    kind: str            # "fire" or "smoke"
    detection: object    # highest-confidence DetectionResult of the latest hit
    hits: int
    window: int
    duration: float      # seconds between first and last hit in the window
    max_confidence: float


class FireRule:
    """
    Turns noisy per-check fire/smoke detections into a confirmed hazard.

    Each call to check() is one fire-model run. A run is a "hit" for a hazard
    type when it has a detection of that type whose box covers at least
    min_area_fraction of the frame. A hazard is confirmed when, among the last
    `window` runs, at least `min_hits` were hits AND the hits span at least
    `min_seconds`. Confirmation is time based so it does not depend on FPS.
    After an alert the same hazard type stays quiet for `cooldown` seconds.

    check() must be called after every fire-model run, including runs that
    found nothing, because misses are what clear the window.
    """

    def __init__(
        self,
        fire: Optional[KindParams] = None,
        smoke: Optional[KindParams] = None,
        confidence_thresholds: Optional[Dict[str, float]] = None,
        min_area_fraction: float = 0.0005,
        cooldown: float = 120.0,
        diagnostics: bool = False,
    ):
        self.params: Dict[str, KindParams] = {
            "fire": fire or KindParams(window=5, min_hits=3, min_seconds=2.0),
            "smoke": smoke or KindParams(window=8, min_hits=5, min_seconds=5.0),
        }
        self.confidence_thresholds = {"fire": 0.0, "smoke": 0.0}
        if confidence_thresholds:
            self.confidence_thresholds.update(confidence_thresholds)
        self.min_area_fraction = min_area_fraction
        self.cooldown = cooldown
        self.diagnostics = diagnostics
        # Per kind: recent checks as (timestamp, best detection or None)
        self._history: Dict[str, Deque[Tuple[float, Optional[object]]]] = {
            kind: deque(maxlen=p.window) for kind, p in self.params.items()
        }
        self._last_alert: Dict[str, float] = {}

    def check(
        self,
        detections: List,
        frame_width: int,
        frame_height: int,
        now: Optional[float] = None,
        camera_id: Optional[str] = None,
    ) -> List[FireAlert]:
        now = time.monotonic() if now is None else now
        frame_area = max(1.0, float(frame_width) * float(frame_height))
        alerts: List[FireAlert] = []

        for kind, params in self.params.items():
            best = None
            raw_best = None
            for det in detections:
                if det.class_name != kind:
                    continue
                if raw_best is None or det.confidence > raw_best.confidence:
                    raw_best = det
                if det.confidence < self.confidence_thresholds.get(kind, 0.0):
                    continue
                if det.area / frame_area < self.min_area_fraction:
                    continue
                if best is None or det.confidence > best.confidence:
                    best = det
            history = self._history[kind]
            history.append((now, best))

            hit_times = [t for t, det in history if det is not None]
            duration = hit_times[-1] - hit_times[0] if hit_times else 0.0
            last = self._last_alert.get(kind)
            cooldown_remaining = (
                max(0.0, self.cooldown - (now - last)) if last is not None else 0.0
            )
            eligible = (
                best is not None
                and len(hit_times) >= params.min_hits
                and duration >= params.min_seconds
                and cooldown_remaining <= 0.0
            )
            if self.diagnostics:
                logger.info(
                    "Fire check camera=%s kind=%s raw_conf=%s box_area=%s "
                    "area_ok=%s hits=%d/%d required_hits=%d span=%.1fs "
                    "required_span=%.1fs cooldown_left=%.1fs eligible=%s",
                    camera_id or "unknown",
                    kind,
                    f"{raw_best.confidence:.2f}" if raw_best is not None else "none",
                    (
                        f"{raw_best.area / frame_area:.5f}"
                        if raw_best is not None else "none"
                    ),
                    best is not None,
                    len(hit_times),
                    params.window,
                    params.min_hits,
                    duration,
                    params.min_seconds,
                    cooldown_remaining,
                    eligible,
                )
            if len(hit_times) < params.min_hits:
                continue
            if duration < params.min_seconds:
                continue
            if best is None:
                # Window still qualifies but this run saw nothing; wait for a
                # fresh hit so the alert carries a current box and frame.
                continue
            if last is not None and now - last < self.cooldown:
                continue

            self._last_alert[kind] = now
            max_conf = max(det.confidence for _, det in history if det is not None)
            alerts.append(
                FireAlert(
                    kind=kind,
                    detection=best,
                    hits=len(hit_times),
                    window=params.window,
                    duration=duration,
                    max_confidence=max_conf,
                )
            )
            logger.info(
                "%s confirmed: %d/%d checks over %.1fs (max conf %.2f)",
                kind, len(hit_times), params.window, duration, max_conf,
            )
        return alerts

    def reset(self) -> None:
        for history in self._history.values():
            history.clear()
        self._last_alert.clear()
