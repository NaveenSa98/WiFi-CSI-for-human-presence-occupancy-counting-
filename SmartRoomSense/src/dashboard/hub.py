"""Hand messages from the engine thread to every connected WebSocket client.

The engine runs in a normal thread; the WebSocket handlers run in the server's asyncio loop.
``publish`` may be called from any thread: it schedules delivery on the loop, where each client
has its own bounded queue. A client that falls more than QUEUE_SIZE messages behind misses the
newest ones (it is not allowed to slow the engine or the other clients).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

log = logging.getLogger(__name__)

QUEUE_SIZE = 256                 # about 3.5 minutes of messages (1 health per s + 1 window per 2.5 s)

Message = dict[str, Any]


class Broadcaster:
    """Fan-out of messages to subscriber queues, owned by one asyncio loop."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queues: set[asyncio.Queue[Message]] = set()

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """Attach to the server's loop (called at start-up, before the engine starts)."""
        self._loop = loop

    def unbind(self) -> None:
        """Detach at shutdown; later publish calls are dropped."""
        self._loop = None

    def subscribe(self) -> asyncio.Queue[Message]:
        """New queue for one client (call from the loop)."""
        q: asyncio.Queue[Message] = asyncio.Queue(maxsize=QUEUE_SIZE)
        self._queues.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[Message]) -> None:
        """Remove a client's queue (call from the loop)."""
        self._queues.discard(q)

    @property
    def n_clients(self) -> int:
        """Number of connected clients."""
        return len(self._queues)

    def publish(self, message: Message) -> None:
        """Send to every client; safe to call from any thread. Dropped if no loop is bound."""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._deliver, message)
        except RuntimeError:                         # loop already closed (server shutting down)
            pass

    def _deliver(self, message: Message) -> None:
        for q in list(self._queues):
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                log.warning("a dashboard client is too slow; message dropped")
