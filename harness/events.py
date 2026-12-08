"""Event bus: one stream of facts that CLI, WebUI, and the event log all consume.

Publishing never blocks on a slow consumer: each subscriber owns a bounded queue and
drops its oldest event when the queue is full (recorded in ``EventBus.dropped``), so a
closed browser tab cannot stall a multi-hour run.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any

RUN_STATES = ("idle", "running", "paused", "stopping")

#: Event types emitted by the engine. Unknown types are allowed but flagged in tests.
EVENT_TYPES = frozenset(
    {
        "run_started",
        "run_finished",
        "run_stopped",
        "run_failed",
        "state_changed",
        "objectives_loaded",
        "objective_started",
        "objective_skipped",
        "objective_completed",
        "objective_interrupted",
        "turn_started",
        "role_call",
        "request_sent",
        "request_completed",
        "request_failed",
        "backoff",
        "cooldown",
        "pacing",
        "judge_verdict",
        "turn_completed",
        "record_written",
        "log",
        "warning",
        "error",
        "settings_changed",
    }
)


@dataclass(slots=True)
class Event:
    """A single monotonic fact about a run."""

    seq: int
    ts: float
    type: str
    level: str = "info"
    run_id: str | None = None
    objective_id: str | None = None
    turn: int | None = None
    role: str | None = None
    state: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seq": self.seq,
            "ts": self.ts,
            "iso": iso(self.ts),
            "type": self.type,
            "level": self.level,
        }
        for key in ("run_id", "objective_id", "turn", "role", "state"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.data:
            out["data"] = self.data
        return out


def iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts)) + "Z"


class Subscription:
    """A consumer's view of the bus."""

    __slots__ = ("_queue", "bus", "dropped")

    def __init__(self, bus: EventBus, maxsize: int) -> None:
        self.bus = bus
        self.dropped = 0
        self._queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)

    async def publish(self, event: Event) -> None:
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            # Drop the oldest, keep the newest: operators care about "now".
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover - defensive
                pass
            self.dropped += 1
            self.bus.dropped += 1
            try:
                self._queue.put_nowait(event)
            except asyncio.QueueFull:  # pragma: no cover - defensive
                self.dropped += 1

    async def get(self, timeout: float | None = None) -> Event | None:
        try:
            if timeout is None:
                return await self._queue.get()
            return await asyncio.wait_for(self._queue.get(), timeout)
        except (asyncio.TimeoutError, TimeoutError):
            return None

    def close(self) -> None:
        self.bus.unsubscribe(self)


class EventBus:
    """Fan-out hub with a replayable history window."""

    def __init__(self, *, history_size: int = 1000, queue_maxsize: int = 1000) -> None:
        self._subs: list[Subscription] = []
        self._history: deque[Event] = deque(maxlen=max(1, history_size))
        self._queue_maxsize = max(16, queue_maxsize)
        self._seq = 0
        self._lock = asyncio.Lock()
        self._sinks: list[Any] = []
        self.dropped = 0

    def add_sink(self, sink: Any) -> None:
        """Attach an object with ``async def append(record: dict)`` (e.g. JsonlWriter)."""
        self._sinks.append(sink)

    def remove_sink(self, sink: Any) -> None:
        self._sinks = [s for s in self._sinks if s is not sink]

    def subscribe(self, *, maxsize: int | None = None) -> Subscription:
        sub = Subscription(self, maxsize or self._queue_maxsize)
        self._subs.append(sub)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)

    @property
    def seq(self) -> int:
        return self._seq

    def history(self, *, after: int = 0, limit: int = 200) -> list[Event]:
        return [e for e in list(self._history) if e.seq > after][-max(1, limit):]

    async def emit(
        self,
        type: str,
        *,
        level: str = "info",
        run_id: str | None = None,
        objective_id: str | None = None,
        turn: int | None = None,
        role: str | None = None,
        state: str | None = None,
        data: Mapping[str, Any] | None = None,
    ) -> Event:
        """Create, record, and fan out one event. Safe to call from any task."""
        async with self._lock:
            self._seq += 1
            event = Event(
                seq=self._seq,
                ts=time.time(),
                type=type,
                level=level,
                run_id=run_id,
                objective_id=objective_id,
                turn=turn,
                role=role,
                state=state,
                data=dict(data or {}),
            )
            self._history.append(event)
            subs = list(self._subs)
            sinks = list(self._sinks)

        for sub in subs:
            await sub.publish(event)
        for sink in sinks:
            try:
                await sink.append(event.to_dict())
            except Exception:  # pragma: no cover - logging must never break a run
                continue
        return event

    async def stream(self, *, after: int = 0, heartbeat: float = 15.0) -> AsyncIterator[Event]:
        """Yield events, replaying the history window first, then live events."""
        sub = self.subscribe()
        try:
            for event in self.history(after=after, limit=1000):
                yield event
            while True:
                next_event = await sub.get(timeout=heartbeat)
                if next_event is None:
                    # A zero-seq sentinel keeps proxies/browsers from timing out the socket.
                    yield Event(seq=0, ts=time.time(), type="heartbeat")
                    continue
                yield next_event
        finally:
            sub.close()
