import logging
import time
from typing import List, Tuple

logger = logging.getLogger("sentinelai.rules.crowd")


class CrowdRule:
    """Detects when person count exceeds configured threshold."""

    def __init__(self, crowd_threshold: int = 10, event_cooldown: int = 60):
        self.crowd_threshold = crowd_threshold
        self.event_cooldown = event_cooldown
        self._last_event_time: float = 0

    def check(self, detections: List) -> Tuple[bool, int]:
        person_count = sum(1 for d in detections if d.class_name == "person")
        if person_count <= self.crowd_threshold:
            return False, person_count
        now = time.time()
        if (now - self._last_event_time) >= self.event_cooldown:
            self._last_event_time = now
            logger.debug(f"High occupancy: count={person_count}, threshold={self.crowd_threshold}")
            return True, person_count
        return False, person_count
