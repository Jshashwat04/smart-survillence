import logging
import asyncio
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from starlette.websockets import WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.database.base import get_db
from app.models.camera import Camera
from app.ai.pipeline.pipeline_manager import pipeline_manager
from app.services.websocket_manager import ws_manager

logger = logging.getLogger("sentinelai.api.surveillance")
router = APIRouter(prefix="/surveillance", tags=["Surveillance"])


async def _mjpeg_generator(camera_db_id: int):
    boundary = b"--frame"
    last_frame_sequence = 0
    while True:
        frame_sequence, jpeg = pipeline_manager.get_frame_snapshot(camera_db_id)
        if jpeg and frame_sequence != last_frame_sequence:
            yield (boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            last_frame_sequence = frame_sequence
        else:
            await asyncio.sleep(0.005)


@router.get("/stream/{camera_id}")
async def stream_camera(camera_id: int, db: Session = Depends(get_db)):
    """MJPEG stream endpoint. No auth so browsers can embed with <img> tag."""
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    live = pipeline_manager.get_status(camera_id)
    if not live or not live["is_running"]:
        raise HTTPException(status_code=503, detail="Camera stream not active. Start the camera first.")
    return StreamingResponse(
        _mjpeg_generator(camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.get("/status")
def get_all_statuses(_=Depends(get_current_user)):
    return pipeline_manager.get_all_statuses()


@router.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    await ws_manager.connect(websocket, "events")
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket, "events")


@router.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    await ws_manager.connect(websocket, "alerts")
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket, "alerts")


@router.websocket("/ws/dashboard")
async def websocket_dashboard(websocket: WebSocket):
    await ws_manager.connect(websocket, "dashboard")
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket, "dashboard")
