from fastapi import APIRouter, Depends

from app.core.security import get_current_user
from app.services.guard_service import GuardConfig, guard_service

router = APIRouter(prefix="/guard", tags=["Guard mode"])


@router.get("")
def get_guard(_=Depends(get_current_user)):
    """Current guard settings and whether guard mode is active right now."""
    return guard_service.status()


@router.put("")
def update_guard(config: GuardConfig, _=Depends(get_current_user)):
    """Save the toggle, schedule and what to watch for. Takes effect immediately."""
    guard_service.save_config(config)
    return guard_service.status()


@router.post("/acknowledge")
def acknowledge_guard(_=Depends(get_current_user)):
    """Called when the alarm banner is acknowledged: the next movement or person alarms again at once."""
    return {"rearmed": True, "epoch": guard_service.rearm()}
