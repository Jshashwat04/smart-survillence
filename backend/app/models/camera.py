from sqlalchemy import Column, Integer, String, Boolean, DateTime, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database.base import Base


class Camera(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), nullable=False)
    camera_id = Column(String(32), unique=True, nullable=False, index=True)
    source = Column(Text, nullable=False)
    source_type = Column(String(16), nullable=False, default="file")  # webcam | rtsp | file
    location = Column(String(256), nullable=True)
    description = Column(Text, nullable=True)
    enabled = Column(Boolean, default=True, nullable=False)
    detection_enabled = Column(Boolean, default=True, nullable=False)
    tracking_enabled = Column(Boolean, default=True, nullable=False)
    status = Column(String(16), default="offline", nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    zones = relationship("Zone", back_populates="camera", cascade="all, delete-orphan")
    events = relationship("Event", back_populates="camera")

    def __repr__(self) -> str:
        return f"<Camera {self.camera_id}: {self.name}>"
