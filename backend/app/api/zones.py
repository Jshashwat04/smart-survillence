import logging
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.database.base import get_db
from app.models.zone import Zone
from app.models.camera import Camera
from app.schemas.zone import ZoneCreate, ZoneUpdate, ZoneResponse
from app.ai.pipeline.pipeline_manager import pipeline_manager

logger = logging.getLogger("sentinelai.api.zones")
router = APIRouter(prefix="/zones", tags=["Zones"])


def _get_zone_or_404(zone_id: int, db: Session) -> Zone:
    zone = db.query(Zone).filter(Zone.id == zone_id).first()
    if not zone:
        raise HTTPException(status_code=404, detail=f"Zone {zone_id} not found")
    return zone


@router.get("", response_model=List[ZoneResponse])
def list_zones(camera_id: Optional[int] = None, db: Session = Depends(get_db), _=Depends(get_current_user)):
    q = db.query(Zone)
    if camera_id is not None:
        q = q.filter(Zone.camera_id == camera_id)
    return q.all()


@router.post("", response_model=ZoneResponse, status_code=status.HTTP_201_CREATED)
def create_zone(zone_data: ZoneCreate, db: Session = Depends(get_db), _=Depends(get_current_user)):
    if not db.query(Camera).filter(Camera.id == zone_data.camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    zone = Zone(**zone_data.model_dump())
    db.add(zone)
    db.commit()
    db.refresh(zone)
    _sync_zones(zone_data.camera_id, db)
    return zone


@router.get("/{zone_id}", response_model=ZoneResponse)
def get_zone(zone_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    return _get_zone_or_404(zone_id, db)


@router.patch("/{zone_id}", response_model=ZoneResponse)
def update_zone(zone_id: int, update_data: ZoneUpdate, db: Session = Depends(get_db), _=Depends(get_current_user)):
    zone = _get_zone_or_404(zone_id, db)
    for field, value in update_data.model_dump(exclude_none=True).items():
        setattr(zone, field, value)
    db.commit()
    db.refresh(zone)
    _sync_zones(zone.camera_id, db)
    return zone


@router.delete("/{zone_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_zone(zone_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    zone = _get_zone_or_404(zone_id, db)
    camera_id = zone.camera_id
    db.delete(zone)
    db.commit()
    _sync_zones(camera_id, db)


def _sync_zones(camera_id: int, db: Session) -> None:
    zones = db.query(Zone).filter(Zone.camera_id == camera_id, Zone.enabled == True).all()
    pipeline_manager.update_zones(camera_id, [
        {"id": z.id, "name": z.name, "coordinates": z.coordinates, "rules": z.rules, "enabled": z.enabled, "color": z.color}
        for z in zones
    ])
