from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Text, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database.base import Base


class Zone(Base):
    __tablename__ = "zones"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(128), nullable=False)
    zone_type = Column(String(16), nullable=False, default="polygon")
    coordinates = Column(JSON, nullable=False, default=list)
    enabled = Column(Boolean, default=True, nullable=False)
    rules = Column(JSON, nullable=False, default=list)
    color = Column(String(16), default="#ef4444")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    camera = relationship("Camera", back_populates="zones")
    events = relationship("Event", back_populates="zone")

    def __repr__(self) -> str:
        return f"<Zone {self.name} on Camera {self.camera_id}>"
