from pydantic import BaseModel, Field
from typing import Literal, Optional
from datetime import datetime


class AlertResponse(BaseModel):
    id: int
    event_id: int
    severity: str
    status: str
    title: str
    description: Optional[str] = None
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    event_type: Optional[str] = None
    camera_name: Optional[str] = None
    camera_identifier: Optional[str] = None
    evidence_path: Optional[str] = None
    feedback: Optional[Literal["correct", "false_alarm"]] = None

    model_config = {"from_attributes": True}


class AlertAcknowledge(BaseModel):
    acknowledged_by: str = ""


class AlertFeedback(BaseModel):
    label: Literal["correct", "false_alarm"]
    note: Optional[str] = Field(default=None, max_length=500)
