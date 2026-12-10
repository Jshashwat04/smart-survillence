import importlib
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.alerts import _event_feedback, submit_alert_feedback
from app.database.base import Base
from app.models.alert import Alert
from app.models.event import Event
from app.schemas.alert import AlertFeedback


def make_session():
    for module_name in (
        "app.models.camera",
        "app.models.system_log",
        "app.models.zone",
    ):
        importlib.import_module(module_name)
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autocommit=False, autoflush=False)()


def test_fire_feedback_is_saved_without_replacing_event_metadata():
    db = make_session()
    try:
        event = Event(
            event_type="FIRE",
            severity="CRITICAL",
            extra_data={"max_confidence": 0.81},
        )
        alert = Alert(
            event=event,
            severity="CRITICAL",
            status="NEW",
            title="Fire Detected",
        )
        db.add(alert)
        db.commit()

        result = submit_alert_feedback(
            alert.id,
            AlertFeedback(label="false_alarm"),
            db,
            SimpleNamespace(username="operator"),
        )

        db.refresh(event)
        assert result == {"message": "Feedback saved", "feedback": "false_alarm", "dataset_saved": False}
        assert event.extra_data["max_confidence"] == 0.81
        assert _event_feedback(event) == "false_alarm"
        assert event.extra_data["human_feedback"]["username"] == "operator"
    finally:
        db.close()


def test_feedback_is_rejected_for_non_fire_events():
    db = make_session()
    try:
        event = Event(event_type="LOITERING", severity="HIGH")
        alert = Alert(
            event=event,
            severity="HIGH",
            status="NEW",
            title="Presence Detected",
        )
        db.add(alert)
        db.commit()

        with pytest.raises(HTTPException) as error:
            submit_alert_feedback(
                alert.id,
                AlertFeedback(label="correct"),
                db,
                SimpleNamespace(username="operator"),
            )

        assert error.value.status_code == 400
    finally:
        db.close()
