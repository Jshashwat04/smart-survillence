import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set
import json

logger = logging.getLogger("sentinelai.websocket")


class ConnectionManager:
    """
    Manages active WebSocket connections and broadcasts messages to all clients.

    Clients connect to named channels (e.g., "events", "alerts", "dashboard").
    A single WebSocket can subscribe to one channel.
    """

    def __init__(self):
        # channel_name → set of WebSocket connections
        self._channels: Dict[str, Set] = {
            "events": set(),
            "alerts": set(),
            "dashboard": set(),
            "stream": set(),
        }
        self._lock = asyncio.Lock()

    async def connect(self, websocket, channel: str = "events") -> None:
        """Accept and register a new WebSocket connection."""
        await websocket.accept()
        async with self._lock:
            if channel not in self._channels:
                self._channels[channel] = set()
            self._channels[channel].add(websocket)
        logger.debug(f"WS connected to channel '{channel}' ({self._count(channel)} total)")

    async def disconnect(self, websocket, channel: str = "events") -> None:
        """Remove a WebSocket connection."""
        async with self._lock:
            self._channels.get(channel, set()).discard(websocket)
        logger.debug(f"WS disconnected from channel '{channel}'")

    async def broadcast(self, channel: str, data: Dict[str, Any]) -> None:
        """Broadcast a JSON message to all connections in a channel."""
        message = json.dumps(data, default=str)
        dead = set()

        connections = set(self._channels.get(channel, set()))
        for ws in connections:
            try:
                await ws.send_text(message)
            except Exception:
                dead.add(ws)

        if dead:
            async with self._lock:
                self._channels.get(channel, set()).difference_update(dead)

    async def broadcast_all(self, data: Dict[str, Any]) -> None:
        """Broadcast to all channels."""
        for channel in self._channels:
            await self.broadcast(channel, data)

    def _count(self, channel: str) -> int:
        return len(self._channels.get(channel, set()))

    @property
    def total_connections(self) -> int:
        return sum(len(v) for v in self._channels.values())


# Global singleton
ws_manager = ConnectionManager()
