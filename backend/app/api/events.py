import logging
from typing import Optional
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload
from sqlalchemy import desc

from app.core.security import get_current_user
from app.database.base import get_db
from app.models.event import Event
from app.schemas.event import EventResponse, EventUpdate

logger = logging.getLogger("sentinelai.api.events")
router = APIRouter(prefix="/events", tags=["Events"])


@router.get("")
def list_events(
    camera_id: Optional[int] = None,
    event_type: Optional[str] = None,
    severity: Optional[str] = None,
    status: Optional[str] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    _=Depends(get_current_user),
):
    q = db.query(Event).options(joinedload(Event.camera), joinedload(Event.zone))
    if camera_id:
        q = q.filter(Event.camera_id == camera_id)
    if event_type:
        q = q.filter(Event.event_type == event_type)
    if severity:
        q = q.filter(Event.severity == severity)
    if status:
        q = q.filter(Event.status == status)
    if date_from:
        q = q.filter(Event.timestamp >= date_from)
    if date_to:
        q = q.filter(Event.timestamp <= date_to)

    total = q.count()
    events = q.order_by(desc(Event.timestamp)).offset((page - 1) * page_size).limit(page_size).all()

    items = []
    for e in events:
        item = EventResponse.model_validate(e)
        if e.camera:
            item.camera_name = e.camera.name
            item.camera_identifier = e.camera.camera_id
        if e.zone:
            item.zone_name = e.zone.name
        items.append(item.model_dump())

    return {"items": items, "total": total, "page": page, "page_size": page_size, "pages": (total + page_size - 1) // page_size}


@router.get("/{event_id}", response_model=EventResponse)
def get_event(event_id: int, db: Session = Depends(get_db), _=Depends(get_current_user)):
    event = db.query(Event).options(joinedload(Event.camera), joinedload(Event.zone)).filter(Event.id == event_id).first()
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    item = EventResponse.model_validate(event)
    if event.camera:
        item.camera_name = event.camera.name
        item.camera_identifier = event.camera.camera_id
    if event.zone:
        item.zone_name = event.zone.name
    return item


@router.patch("/{event_id}")
def update_event(event_id: int, update_data: EventUpdate, db: Session = Depends(get_db), _=Depends(get_current_user)):
    event = db.query(Event).filter(Event.id == event_id).first()
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    if update_data.status:
        event.status = update_data.status
    db.commit()
    return {"message": "Event updated"}
