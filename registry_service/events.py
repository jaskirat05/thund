from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from .models import RegistryEvent


class InMemoryEventHub:
    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[RegistryEvent]] = set()

    async def publish(self, event: RegistryEvent) -> None:
        stale: list[asyncio.Queue[RegistryEvent]] = []
        for queue in self._subscribers:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                stale.append(queue)

        for queue in stale:
            self._subscribers.discard(queue)

    async def subscribe(self) -> AsyncIterator[RegistryEvent]:
        queue: asyncio.Queue[RegistryEvent] = asyncio.Queue(maxsize=100)
        self._subscribers.add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._subscribers.discard(queue)
