from pydantic import BaseModel, field_serializer
from typing import Optional
from datetime import datetime
from urllib.parse import urlsplit, urlunsplit


class CameraCreate(BaseModel):
    name: str
    camera_id: str
    source: str
    source_type: str = "file"
    location: Optional[str] = None
    description: Optional[str] = None
    enabled: bool = True
    detection_enabled: bool = True
    tracking_enabled: bool = True


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    source: Optional[str] = None
    source_type: Optional[str] = None
    location: Optional[str] = None
    description: Optional[str] = None
    enabled: Optional[bool] = None
    detection_enabled: Optional[bool] = None
    tracking_enabled: Optional[bool] = None


class CameraResponse(BaseModel):
    id: int
    name: str
    camera_id: str
    source: str
    source_type: str
    location: Optional[str] = None
    description: Optional[str] = None
    enabled: bool
    detection_enabled: bool
    tracking_enabled: bool
    status: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    @field_serializer("source")
    def redact_rtsp_credentials(self, source: str) -> str:
        parsed = urlsplit(source)
        if parsed.scheme.lower() not in {"rtsp", "rtsps"} or "@" not in parsed.netloc:
            return source
        host = parsed.netloc.rsplit("@", 1)[1]
        return urlunsplit((parsed.scheme, f"***@{host}", parsed.path, parsed.query, parsed.fragment))

    model_config = {"from_attributes": True}
