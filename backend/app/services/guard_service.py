"""Guard mode: 'nobody should be here' watching, switched on by a toggle and/or a weekly schedule.

While active, the pipelines raise alerts for any person and for any larger movement
(a chair moved, a bottle knocked over, a mouse or keyboard pushed). The setting is kept in
the settings table so it survives restarts.
"""
import json
import logging
import re
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("sentinelai.guard")

SETTING_KEY = "guard.config"
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class GuardConfig(BaseModel):
    enabled: bool = False                 # manual switch: guard is on right now
    schedule_enabled: bool = False        # also guard automatically during the schedule
    days: List[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6])  # Mon=0 .. Sun=6
    start: str = "20:00"                  # a window that starts on one of the days...
    end: str = "07:00"                    # ...and may run past midnight into the next morning
    detect_people: bool = True
    detect_motion: bool = True

    @field_validator("start", "end")
    @classmethod
    def _check_time(cls, value: str) -> str:
        if not _TIME.match(value):
            raise ValueError("time must look like HH:MM (24-hour)")
        return value

    @field_validator("days")
    @classmethod
    def _check_days(cls, value: List[int]) -> List[int]:
        if any(day < 0 or day > 6 for day in value):
            raise ValueError("days must be 0 (Monday) to 6 (Sunday)")
        return sorted(set(value))


def _minutes(text: str) -> int:
    hours, minutes = text.split(":")
    return int(hours) * 60 + int(minutes)


def in_schedule(config: GuardConfig, now: datetime) -> bool:
    """True if `now` falls inside the weekly window. A window belongs to the day it starts on."""
    start, end = _minutes(config.start), _minutes(config.end)
    minute = now.hour * 60 + now.minute
    today = now.weekday()
    yesterday = (today - 1) % 7
    if start == end:  # whole day
        return today in config.days
    if start < end:  # same-day window
        return today in config.days and start <= minute < end
    # overnight window: evening part belongs to today, morning part to the day before
    return (today in config.days and minute >= start) or (yesterday in config.days and minute < end)


class GuardService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._config = GuardConfig()
        self._loaded = False
        self._epoch = 0

    # -- storage ------------------------------------------------------------------
    def _load(self) -> None:
        if self._loaded:
            return
        try:
            from app.database.base import SessionLocal
            from app.models.setting import Setting

            db = SessionLocal()
            try:
                row = db.query(Setting).filter(Setting.key == SETTING_KEY).first()
                if row and row.value:
                    self._config = GuardConfig(**json.loads(row.value))
            finally:
                db.close()
        except Exception as exc:
            logger.warning("Could not load guard settings, using defaults: %s", exc)
        self._loaded = True

    def get_config(self) -> GuardConfig:
        with self._lock:
            self._load()
            return self._config.model_copy()

    def save_config(self, config: GuardConfig) -> GuardConfig:
        from app.database.base import SessionLocal
        from app.models.setting import Setting

        db = SessionLocal()
        try:
            row = db.query(Setting).filter(Setting.key == SETTING_KEY).first()
            payload = config.model_dump_json()
            if row is None:
                db.add(Setting(key=SETTING_KEY, value=payload, category="guard",
                               description="Guard mode toggle and weekly schedule"))
            else:
                row.value = payload
            db.commit()
        finally:
            db.close()
        with self._lock:
            self._config = config
            self._loaded = True
        logger.info("Guard settings saved: enabled=%s schedule=%s", config.enabled, config.schedule_enabled)
        return config

    # -- state --------------------------------------------------------------------
    def status(self, now: Optional[datetime] = None) -> Dict[str, Any]:
        config = self.get_config()
        now = now or datetime.now()
        if config.enabled:
            active, reason = True, "manual"
        elif config.schedule_enabled and in_schedule(config, now):
            active, reason = True, "schedule"
        else:
            active, reason = False, "off"
        return {"active": active, "reason": reason, "config": config.model_dump()}

    def rearm(self) -> int:
        """The operator acknowledged the alarm: pipelines clear their hold-off and alert on the next sighting."""
        with self._lock:
            self._epoch += 1
            return self._epoch

    def rearm_epoch(self) -> int:
        with self._lock:
            return self._epoch

    def is_active(self, now: Optional[datetime] = None) -> bool:
        return bool(self.status(now)["active"])


guard_service = GuardService()
