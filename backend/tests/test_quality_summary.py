from datetime import datetime, timezone

from app.api.feedback import feedback_summary
from app.models.event import Event
from tests.test_alert_feedback import make_session


def _event(kind, label=None):
    extra = {"human_feedback": {"label": label}} if label else {}
    return Event(event_type=kind, severity="HIGH", timestamp=datetime.now(timezone.utc), extra_data=extra)


def test_summary_counts_answers_and_computes_rates():
    db = make_session()
    try:
        db.add_all([
            _event("FIRE", "correct"),
            _event("FIRE", "false_alarm"),
            _event("FIRE", "false_alarm"),
            _event("SMOKE", "correct"),
            _event("SCREEN_FIRE_SUSPECTED", "correct"),
            _event("SCREEN_FIRE_SUSPECTED", "correct"),
            _event("SCREEN_FIRE_SUSPECTED", "correct"),
            _event("FIRE"),                      # never answered
            _event("GUARD_PERSON"),
        ])
        db.commit()
        result = feedback_summary(days=7, db=db, _=None)
    finally:
        db.close()

    assert result["by_type"]["FIRE"] == {"correct": 1, "false_alarm": 2, "unanswered": 1}
    assert result["real_answered"] == 4            # FIRE + SMOKE answers
    assert result["alert_precision"] == 0.5        # 2 correct of 4
    assert result["false_alarm_filter"] == {
        "caught_as_screen": 3, "still_red_false_alarms": 2, "caught_rate": 0.6,
    }
    assert result["unanswered_total"] == 1
    assert result["guard_alerts_7d"] == 1
    assert len(result["daily"]) == 7
    today = result["daily"][-1]
    assert (today["confirmed"], today["false_alarms"], today["screen_warnings"]) == (2, 2, 3)
    assert {"positive", "negative", "total", "next_target"} <= set(result["dataset"])
