"""Durable newline-delimited JSON logging.

Durability model
----------------
* Appends are single, complete, self-contained lines performed under a lock, then
  ``flush()``-ed (and ``fsync``-ed every ``fsync_every`` records). A crash therefore
  loses at most the record that was in flight, and a torn tail line is recoverable by
  the tolerant reader rather than poisoning the whole file.
* File work runs on a worker thread via :func:`asyncio.to_thread` so long runs never
  block the event loop; a ``threading.Lock`` keeps the writer correct even when called
  from more than one thread, and an ``asyncio.Lock`` preserves record ordering.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.fileio import ensure_parent


class _LineEncoder(json.JSONEncoder):
    """Never explode on an unexpected type in a record; stringify it instead."""

    def default(self, o: Any) -> Any:
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, (set, frozenset)):
            return sorted(str(x) for x in o)
        return repr(o)


def dumps(record: Mapping[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"), cls=_LineEncoder)


@dataclass(slots=True)
class ReadStats:
    """Outcome of reading a results file."""

    path: str
    total_lines: int = 0
    parsed: int = 0
    skipped: int = 0
    truncated_tail: bool = False
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total_lines": self.total_lines,
            "parsed": self.parsed,
            "skipped": self.skipped,
            "truncated_tail": self.truncated_tail,
            "errors": self.errors[:20],
        }


class JsonlWriter:
    """Append-only JSONL sink with ordered, flush-per-record semantics."""

    __slots__ = (
        "_fh",
        "_async_lock",
        "_thread_lock",
        "_closed",
        "_count",
        "_fsync_every",
        "_pending",
        "path",
    )

    def __init__(self, path: Path | str, *, fsync_every: int = 1) -> None:
        self.path = Path(path)
        self._fsync_every = max(0, int(fsync_every))
        self._thread_lock = threading.Lock()
        self._async_lock = asyncio.Lock()
        self._fh = None
        self._closed = False
        self._count = 0
        self._pending = 0

    @property
    def written(self) -> int:
        return self._count

    @property
    def closed(self) -> bool:
        return self._closed

    def _open(self) -> Any:
        if self._fh is None or self._fh.closed:
            ensure_parent(self.path)
            # A crashed process can leave a torn final line. Isolate it with a newline
            # so this run's first record is not glued onto unparsable bytes; the reader
            # will still report it as a skipped line.
            needs_break = False
            try:
                if self.path.exists() and self.path.stat().st_size > 0:
                    with self.path.open("rb") as probe:
                        probe.seek(-1, os.SEEK_END)
                        needs_break = probe.read(1) not in (b"\n", b"\r")
            except OSError:
                needs_break = False
            self._fh = self.path.open("a", encoding="utf-8", newline="\n")
            if needs_break:
                self._fh.write("\n")
                self._fh.flush()
        return self._fh

    def _append_line(self, line: str) -> None:
        """Write one line. Caller must hold ``_thread_lock``."""
        handle = self._open()
        handle.write(line)
        handle.write("\n")
        handle.flush()
        self._pending += 1
        if self._fsync_every and self._pending >= self._fsync_every:
            try:
                os.fsync(handle.fileno())
            except OSError:
                # fsync can be unsupported on some filesystems; flush already happened.
                pass
            self._pending = 0
        self._count += 1

    def _append_sync(self, line: str) -> None:
        with self._thread_lock:
            self._append_line(line)

    async def append(self, record: Mapping[str, Any]) -> None:
        """Persist one record. Raises if the file cannot be written."""
        if self._closed:
            raise RuntimeError(f"Writer for {self.path} is closed")
        line = dumps(record)
        async with self._async_lock:
            await asyncio.to_thread(self._append_sync, line)

    def append_nowait(self, record: Mapping[str, Any]) -> None:
        """Synchronous append used by shutdown paths that must not await."""
        with self._thread_lock:
            if self._closed:
                return
            self._append_line(dumps(record))

    async def flush(self) -> None:
        async with self._async_lock:
            await asyncio.to_thread(self._flush_sync)

    def _flush_sync(self) -> None:
        with self._thread_lock:
            if self._fh is not None and not self._fh.closed:
                self._fh.flush()
                try:
                    os.fsync(self._fh.fileno())
                except OSError:
                    pass
                self._pending = 0

    async def close(self) -> None:
        async with self._async_lock:
            if self._closed:
                return
            self._closed = True
            await asyncio.to_thread(self._close_sync)

    def _close_sync(self) -> None:
        with self._thread_lock:
            if self._fh is not None and not self._fh.closed:
                try:
                    self._fh.flush()
                    os.fsync(self._fh.fileno())
                except OSError:
                    pass
                self._fh.close()
            self._fh = None

    def close_sync(self) -> None:
        """Synchronous close for cancellation/shutdown paths that cannot await."""
        if self._closed:
            return
        self._closed = True
        self._close_sync()

    async def __aenter__(self) -> JsonlWriter:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


def iter_jsonl(path: Path | str) -> Iterator[tuple[int, dict[str, Any] | None, str | None]]:
    """Yield ``(line_number, record_or_None, error_or_None)`` for every line.

    Blank lines are skipped silently. A malformed final line is reported once and
    treated as a torn write from an interrupted process, never as a fatal error.
    """
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="replace", newline="\n") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                yield lineno, None, f"line {lineno}: {exc.msg} at column {exc.colno}"
                continue
            if not isinstance(value, dict):
                yield lineno, None, f"line {lineno}: expected a JSON object, got {type(value).__name__}"
                continue
            yield lineno, value, None


def load_records(path: Path | str) -> tuple[list[dict[str, Any]], ReadStats]:
    """Read a results file tolerantly, returning usable records plus diagnostics."""
    path = Path(path)
    stats = ReadStats(path=str(path))
    records: list[dict[str, Any]] = []
    if not path.exists():
        stats.errors.append("file does not exist")
        return records, stats

    last_error_line = 0
    total_lines = 0
    for lineno, record, error in iter_jsonl(path):
        total_lines = max(total_lines, lineno)
        if record is not None:
            records.append(record)
        else:
            stats.skipped += 1
            stats.errors.append(error or f"line {lineno}: unreadable")
            last_error_line = max(last_error_line, lineno)

    stats.parsed = len(records)
    stats.total_lines = total_lines
    # Count trailing newlines to spot a torn final record.
    try:
        with path.open("rb") as binary:
            binary.seek(max(0, binary.seek(0, os.SEEK_END) - 1))
            tail = binary.read(1)
        if total_lines and tail not in (b"\n", b"\r"):
            stats.truncated_tail = True
    except OSError:  # pragma: no cover - unreadable file already reported
        pass
    if stats.skipped and last_error_line == total_lines:
        stats.truncated_tail = True
    return records, stats
