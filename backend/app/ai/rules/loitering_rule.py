import logging
import time
from typing import Dict, List, Tuple

logger = logging.getLogger("sentinelai.rules.loitering")


class LoiteringRule:
    """Detects prolonged presence of a tracked person."""

    def __init__(self, loitering_threshold: int = 60, event_cooldown: int = 60):
        self.loitering_threshold = loitering_threshold
        self.event_cooldown = event_cooldown
        self._first_seen: Dict[int, float] = {}
        self._last_event: Dict[int, float] = {}

    def check(self, detection) -> Tuple[bool, float]:
        if detection.track_id is None:
            return False, 0.0
        tid = detection.track_id
        now = time.time()
        if tid not in self._first_seen:
            self._first_seen[tid] = now
        dwell = now - self._first_seen[tid]
        if dwell < self.loitering_threshold:
            return False, dwell
        last = self._last_event.get(tid, 0)
        if (now - last) >= self.event_cooldown:
            self._last_event[tid] = now
            logger.debug(f"Loitering: track_id={tid} dwell={dwell:.1f}s")
            return True, dwell
        return False, dwell

    def get_dwell_time(self, track_id: int) -> float:
        if track_id not in self._first_seen:
            return 0.0
        return time.time() - self._first_seen[track_id]

    def cleanup_stale_tracks(self, active_track_ids: List[int]) -> None:
        active_set = set(active_track_ids)
        for tid in list(self._first_seen.keys()):
            if tid not in active_set:
                self._first_seen.pop(tid, None)
                self._last_event.pop(tid, None)
