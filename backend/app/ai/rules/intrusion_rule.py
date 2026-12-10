import logging
import time
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("sentinelai.rules.intrusion")


def _point_in_polygon(px, py, polygon):
    """Ray-casting point-in-polygon test."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


class IntrusionRule:
    """Detects when a tracked person enters a restricted zone."""

    def __init__(self, event_cooldown: int = 30):
        self.event_cooldown = event_cooldown
        self._cooldowns: Dict[Tuple[int, int], float] = {}
        self._currently_inside: Dict[Tuple[int, int], bool] = {}

    def check(self, detection, zone_id, zone_coordinates, frame_width, frame_height):
        if detection.track_id is None:
            return False
        polygon = [(pt["x"] * frame_width, pt["y"] * frame_height) for pt in zone_coordinates]
        cx, cy = detection.center
        is_inside = _point_in_polygon(cx, cy, polygon)
        key = (detection.track_id, zone_id)
        was_inside = self._currently_inside.get(key, False)
        self._currently_inside[key] = is_inside
        if not is_inside:
            return False
        now = time.time()
        last_event = self._cooldowns.get(key, 0)
        if not was_inside or (now - last_event) >= self.event_cooldown:
            self._cooldowns[key] = now
            logger.debug(f"Intrusion: track_id={detection.track_id} zone_id={zone_id}")
            return True
        return False

    def cleanup_stale_tracks(self, active_track_ids):
        active_set = set(active_track_ids)
        stale = [k for k in self._currently_inside if k[0] not in active_set]
        for k in stale:
            self._currently_inside.pop(k, None)
            self._cooldowns.pop(k, None)
