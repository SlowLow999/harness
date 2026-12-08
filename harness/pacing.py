"""The pacing engine.

Two independent guarantees, both cheap to reason about:

1. **Concurrency cap** - an :class:`asyncio.Semaphore` sized from ``pacing.concurrency``
   (default 1) bounds in-flight HTTP requests.
2. **Minimum spacing** - a shared monotonic "next allowed send" timestamp spaces the
   *starts* of requests by at least ``min_delay_seconds`` (plus optional jitter), so a
   burst of workers cannot stampede a rate-limited tier.

Callers take a slot with :meth:`Pacer.slot`, which holds the concurrency gate, waits
for the shared send timestamp, and always releases the gate. A ``Retry-After`` from the
server pushes that timestamp forward for *every* worker via :meth:`Pacer.penalize`,
which is what keeps a run polite after a 429 instead of letting five workers each
discover the limit.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

REASON_SPACING = "min_delay"
REASON_COOLDOWN = "retry_after_cooldown"
REASON_BACKOFF = "backoff"


@dataclass(slots=True)
class WaitInfo:
    """Why a worker was waiting, for surfacing to operators."""

    reason: str
    waited_seconds: float
    detail: str = ""
    role: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "waited_seconds": round(self.waited_seconds, 3),
            "detail": self.detail,
            "role": self.role,
        }


WaitCallback = Callable[[WaitInfo], Awaitable[None]]


class Pacer:
    """Gentle, observable request pacing."""

    __slots__ = (
        "_busy",
        "_cooldown_until",
        "_gate",
        "_jitter",
        "_lock",
        "_min_delay",
        "_next_allowed",
        "_on_wait",
        "_requests",
        "_sleeper",
        "_started_at",
        "clock",
        "concurrency",
    )

    def __init__(
        self,
        *,
        concurrency: int = 1,
        min_delay_seconds: float = 1.0,
        jitter_seconds: float = 0.0,
        on_wait: WaitCallback | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if concurrency < 1:
            raise ValueError("pacing.concurrency must be >= 1")
        if min_delay_seconds < 0:
            raise ValueError("pacing.min_delay_seconds must be >= 0")
        self.concurrency = int(concurrency)
        self.clock = clock
        self._sleeper = sleeper
        self._gate = asyncio.Semaphore(self.concurrency)
        self._lock = asyncio.Lock()
        self._min_delay = float(min_delay_seconds)
        self._jitter = max(0.0, float(jitter_seconds))
        self._next_allowed = 0.0
        self._cooldown_until = 0.0
        self._on_wait = on_wait
        self._requests = 0
        self._busy = 0
        self._started_at = clock()

    # -- live tuning ---------------------------------------------------------------
    def update(self, *, min_delay_seconds: float | None = None, jitter_seconds: float | None = None) -> None:
        """Apply pacing changes that take effect on the next request."""
        if min_delay_seconds is not None:
            if min_delay_seconds < 0:
                raise ValueError("pacing.min_delay_seconds must be >= 0")
            self._min_delay = float(min_delay_seconds)
        if jitter_seconds is not None:
            self._jitter = max(0.0, float(jitter_seconds))

    @property
    def min_delay_seconds(self) -> float:
        return self._min_delay

    @property
    def jitter_seconds(self) -> float:
        return self._jitter

    @property
    def requests_sent(self) -> int:
        return self._requests

    @property
    def in_flight(self) -> int:
        """Requests inside the HTTP call right now."""
        return self._busy

    @property
    def queued(self) -> int:
        """Slots taken but still waiting for their send timestamp."""
        return max(0, (self.concurrency - self._gate._value) - self._busy)  # noqa: SLF001

    def cooldown_remaining(self) -> float:
        return max(0.0, self._cooldown_until - self.clock())

    # -- core ----------------------------------------------------------------------
    @asynccontextmanager
    async def slot(self, *, role: str | None = None) -> AsyncIterator[float]:
        """Hold a concurrency slot and yield once it is time to send.

        Yields the seconds spent waiting for pacing (not including retry backoff).
        """
        await self._gate.acquire()
        try:
            waited = await self._wait_for_turn(role=role)
            self._busy += 1
            try:
                yield waited
            finally:
                self._busy -= 1
        finally:
            self._gate.release()

    async def _wait_for_turn(self, *, role: str | None) -> float:
        async with self._lock:
            now = self.clock()
            target = now
            if self._next_allowed:
                target = max(target, self._next_allowed)
            reason: str | None = None
            detail = ""
            if self._cooldown_until > target:
                target = self._cooldown_until
                reason, detail = REASON_COOLDOWN, "honouring a server Retry-After window"
            elif self._next_allowed > now:
                reason, detail = REASON_SPACING, "min_delay_seconds spacing"
            delay = max(0.0, target - now)
            spacing = self._min_delay
            if self._jitter:
                spacing += random.uniform(0.0, self._jitter)
            self._next_allowed = max(target, now) + spacing
            self._requests += 1
        if delay > 1e-6:
            if reason is not None:
                await self._notify(WaitInfo(reason, delay, detail, role))
            await self._sleeper(delay)
        return delay

    def penalize(self, seconds: float) -> float:
        """Push the global send timestamp forward (429 / Retry-After). Returns added delay."""
        seconds = max(0.0, float(seconds))
        if seconds == 0:
            return 0.0
        until = self.clock() + seconds
        added = max(0.0, until - self._cooldown_until)
        self._cooldown_until = max(self._cooldown_until, until)
        self._next_allowed = max(self._next_allowed, self._cooldown_until)
        return added

    async def wait_backoff(self, seconds: float, *, role: str | None = None, detail: str = "") -> float:
        """Sleep out a retry backoff. The concurrency slot is *not* held while waiting."""
        seconds = max(0.0, float(seconds))
        if seconds > 0:
            now = self.clock()
            async with self._lock:
                # Nobody else should start a request during this window either.
                self._next_allowed = max(self._next_allowed, now + seconds)
            await self._sleeper(seconds)
            await self._notify(WaitInfo(REASON_BACKOFF, seconds, detail, role))
        return seconds

    def snapshot(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "in_flight": self.in_flight,
            "queued": self.queued,
            "requests_sent": self._requests,
            "min_delay_seconds": round(self._min_delay, 3),
            "jitter_seconds": round(self._jitter, 3),
            "cooldown_remaining_seconds": round(self.cooldown_remaining(), 3),
            "elapsed_seconds": round(self.clock() - self._started_at, 3),
        }

    async def _notify(self, info: WaitInfo) -> None:
        if self._on_wait is None:
            return
        try:
            await self._on_wait(info)
        except Exception:  # pragma: no cover - observability must never break pacing
            pass

    async def shutdown(self) -> None:
        """Reset timers so a teardown cannot leave a stale global cooldown."""
        self._cooldown_until = 0.0
        self._next_allowed = 0.0
