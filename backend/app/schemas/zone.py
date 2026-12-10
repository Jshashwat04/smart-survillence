from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime


class ZoneCreate(BaseModel):
    camera_id: int
    name: str
    zone_type: str = "polygon"
    coordinates: List[dict] = []
    enabled: bool = True
    rules: List[str] = ["intrusion"]
    color: str = "#ef4444"


class ZoneUpdate(BaseModel):
    name: Optional[str] = None
    zone_type: Optional[str] = None
    coordinates: Optional[List[dict]] = None
    enabled: Optional[bool] = None
    rules: Optional[List[str]] = None
    color: Optional[str] = None


class ZoneResponse(BaseModel):
    id: int
    camera_id: int
    name: str
    zone_type: str
    coordinates: List[dict]
    enabled: bool
    rules: List[str]
    color: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    model_config = {"from_attributes": True}
