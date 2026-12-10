from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database.base import Base


class Event(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True)
    zone_id = Column(Integer, ForeignKey("zones.id", ondelete="SET NULL"), nullable=True)
    event_type = Column(String(32), nullable=False, index=True)
    severity = Column(String(16), nullable=False, default="MEDIUM")
    timestamp = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    confidence = Column(Float, nullable=True)
    description = Column(Text, nullable=True)
    track_id = Column(Integer, nullable=True)
    evidence_path = Column(Text, nullable=True)
    clip_path = Column(Text, nullable=True)
    status = Column(String(16), nullable=False, default="active")
    extra_data = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    camera = relationship("Camera", back_populates="events")
    zone = relationship("Zone", back_populates="events")
    alert = relationship("Alert", back_populates="event", uselist=False)

    def __repr__(self) -> str:
        return f"<Event {self.event_type} [{self.severity}] at {self.timestamp}>"
