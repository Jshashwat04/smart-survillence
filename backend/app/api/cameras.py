import logging
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.database.base import get_db
from app.models.camera import Camera
from app.models.zone import Zone
from app.schemas.camera import CameraCreate, CameraUpdate, CameraResponse
from app.ai.pipeline.pipeline_manager import pipeline_manager

logger = logging.getLogger("sentinelai.api.cameras")
router = APIRouter(prefix="/cameras", tags=["Cameras"])


def _get_camera_or_404(camera_id: int, db: Session) -> Camera:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail=f"Camera {camera_id} not found")
    return cam


@router.get("", response_model=List[CameraResponse])
def list_cameras(db: Session = Depends(get_db), _=Depends(get_current_user)):
    cameras = db.query(Camera).all()
    for cam in cameras:
        live = pipeline_manager.get_status(cam.id)
        if live and live["is_running"]:
            cam.status = "online"
    return cameras


@router.post("", response_model=CameraResponse, status_code=status.HTTP_201_CREATED)
def create_camera(camera_data: CameraCreate, db: Session = Depends(get_db), _=Depends(get_current_user)):
    if db.query(Camera).filter(Camera.camera_id == camera_data.camera_id).first():
        raise HTTPException(status_code=400, detail="Camera ID already exists")
    camera = Camera(**camera_data.model_dump())
    db.add(camera)
    db.commit()
    db.refresh(camera)
    logger.info(f"Camera created: {camera.camera_id}")
    return camera


@router.get("/{camera_id}", response_model=CameraResponse)
def get_camera(camera_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    return _get_camera_or_404(camera_id, db)


@router.patch("/{camera_id}", response_model=CameraResponse)
def update_camera(camera_id: int, update_data: CameraUpdate, db: Session = Depends(get_db), _=Depends(get_current_user)):
    cam = _get_camera_or_404(camera_id, db)
    for field, value in update_data.model_dump(exclude_none=True).items():
        setattr(cam, field, value)
    db.commit()
    db.refresh(cam)
    return cam


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_camera(camera_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    cam = _get_camera_or_404(camera_id, db)
    pipeline_manager.stop_camera(camera_id)
    db.delete(cam)
    db.commit()


@router.post("/{camera_id}/start")
def start_surveillance(camera_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    cam = _get_camera_or_404(camera_id, db)
    if not cam.enabled:
        raise HTTPException(status_code=400, detail="Camera is disabled")
    zones = db.query(Zone).filter(Zone.camera_id == camera_id, Zone.enabled == True).all()
    zone_data = [
        {"id": z.id, "name": z.name, "coordinates": z.coordinates, "rules": z.rules, "enabled": z.enabled, "color": z.color}
        for z in zones
    ]
    success = pipeline_manager.start_camera(
        camera_db_id=cam.id, camera_id=cam.camera_id,
        source=cam.source, zones=zone_data, tracking_enabled=cam.tracking_enabled,
    )
    if not success:
        raise HTTPException(status_code=500, detail="Failed to start pipeline. Check model path in settings.")
    cam.status = "online"
    db.commit()
    return {"message": f"Surveillance started for {cam.camera_id}"}


@router.post("/{camera_id}/stop")
def stop_surveillance(camera_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    cam = _get_camera_or_404(camera_id, db)
    pipeline_manager.stop_camera(camera_id)
    cam.status = "offline"
    db.commit()
    return {"message": f"Surveillance stopped for {cam.camera_id}"}


@router.get("/{camera_id}/status")
def get_camera_status(camera_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    cam = _get_camera_or_404(camera_id, db)
    live = pipeline_manager.get_status(camera_id)
    return {"camera_id": cam.camera_id, "name": cam.name, "db_status": cam.status, "pipeline": live}
