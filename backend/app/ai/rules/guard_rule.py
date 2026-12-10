"""Decides when guard-mode sightings become alerts. All timing is in seconds."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]


@dataclass
class GuardAlert:
    kind: str                      # "person" or "motion"
    duration: float                # seconds it has been continuously seen
    box: Optional[Box] = None      # where (largest motion box, or None for a person alert)


def _center_inside(box: Box, outer: Sequence[float]) -> bool:
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


class GuardRule:
    def __init__(
        self,
        person_seconds: float = 2.0,
        motion_seconds: float = 1.0,
        gap_seconds: float = 1.5,
        cooldown: float = 30.0,
    ) -> None:
        self.person_seconds = person_seconds
        self.motion_seconds = motion_seconds
        self.gap_seconds = gap_seconds  # how long a sighting may flicker out before the timer restarts
        self.cooldown = cooldown
        self.reset()

    def reset(self) -> None:
        self._first: Dict[str, Optional[float]] = {"person": None, "motion": None}
        self._last_seen: Dict[str, float] = {}
        self._last_alert: Dict[str, float] = {}

    def clear_cooldowns(self) -> None:
        """Operator pressed Acknowledge: the next sighting alerts immediately."""
        self._last_alert.clear()

    def _track(self, kind: str, present: bool, now: float, needed: float, box: Optional[Box]) -> Optional[GuardAlert]:
        if present:
            last = self._last_seen.get(kind)
            if self._first[kind] is None or last is None or now - last > self.gap_seconds:
                self._first[kind] = now
            self._last_seen[kind] = now
            duration = now - self._first[kind]
            alerted = self._last_alert.get(kind)
            if duration >= needed and (alerted is None or now - alerted >= self.cooldown):
                self._last_alert[kind] = now
                return GuardAlert(kind, duration, box)
        elif self._first[kind] is not None:
            last = self._last_seen.get(kind, now)
            if now - last > self.gap_seconds:
                self._first[kind] = None
        return None

    def check(
        self,
        now: float,
        person_boxes: Sequence[Sequence[float]],
        motion_boxes: Sequence[Box],
    ) -> List[GuardAlert]:
        alerts: List[GuardAlert] = []
        person_alert = self._track("person", bool(person_boxes), now, self.person_seconds, None)
        if person_alert:
            alerts.append(person_alert)

        # Movement that is just a person walking is already covered by the person alert.
        other_motion = [box for box in motion_boxes if not any(_center_inside(box, p) for p in person_boxes)]
        largest = max(other_motion, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if other_motion else None
        motion_alert = self._track("motion", bool(other_motion), now, self.motion_seconds, largest)
        if motion_alert:
            alerts.append(motion_alert)
        return alerts
