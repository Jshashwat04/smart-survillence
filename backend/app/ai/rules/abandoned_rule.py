import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger("sentinelai.rules.abandoned")

ABANDONED_CLASSES = {"backpack", "handbag", "suitcase", "umbrella", "bottle", "laptop"}
MOVEMENT_THRESHOLD_PX = 30


@dataclass
class TrackedObject:
    class_name: str
    first_seen: float
    last_seen: float
    initial_center: Tuple[float, float]
    last_center: Tuple[float, float]
    event_fired: bool = False


class AbandonedObjectRule:
    """
    [EXPERIMENTAL] Detects objects that remain stationary and unattended.
    Events from this rule should be treated as investigatory, not confirmatory.
    """

    def __init__(self, abandoned_threshold: int = 120, event_cooldown: int = 120):
        self.abandoned_threshold = abandoned_threshold
        self.event_cooldown = event_cooldown
        self._tracked: Dict[int, TrackedObject] = {}

    def check(self, detections: List) -> List:
        now = time.time()
        triggered = []
        current_ids = set()

        for det in detections:
            if det.class_name not in ABANDONED_CLASSES or det.track_id is None:
                continue
            tid = det.track_id
            current_ids.add(tid)
            cx, cy = det.center

            if tid not in self._tracked:
                self._tracked[tid] = TrackedObject(
                    class_name=det.class_name, first_seen=now, last_seen=now,
                    initial_center=(cx, cy), last_center=(cx, cy),
                )
                continue

            obj = self._tracked[tid]
            obj.last_seen = now
            dist = np.hypot(cx - obj.last_center[0], cy - obj.last_center[1])
            if dist > MOVEMENT_THRESHOLD_PX:
                obj.initial_center = (cx, cy)
                obj.first_seen = now
                obj.event_fired = False
            obj.last_center = (cx, cy)

            stationary_duration = now - obj.first_seen
            if stationary_duration >= self.abandoned_threshold and not obj.event_fired:
                obj.event_fired = True
                triggered.append(det)
                logger.debug(f"[EXPERIMENTAL] Abandoned {det.class_name} track_id={tid} duration={stationary_duration:.0f}s")

        stale = [tid for tid in self._tracked if tid not in current_ids]
        for tid in stale:
            if now - self._tracked[tid].last_seen > 10:
                del self._tracked[tid]

        return triggered
