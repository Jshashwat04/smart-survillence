from pydantic import BaseModel
from typing import Optional, Any, Dict
from datetime import datetime


class EventResponse(BaseModel):
    id: int
    camera_id: Optional[int] = None
    zone_id: Optional[int] = None
    event_type: str
    severity: str
    timestamp: datetime
    confidence: Optional[float] = None
    description: Optional[str] = None
    track_id: Optional[int] = None
    evidence_path: Optional[str] = None
    clip_path: Optional[str] = None
    status: str
    extra_data: Optional[Dict[str, Any]] = None
    created_at: Optional[datetime] = None
    camera_name: Optional[str] = None
    camera_identifier: Optional[str] = None
    zone_name: Optional[str] = None

    model_config = {"from_attributes": True}


class EventUpdate(BaseModel):
    status: Optional[str] = None
