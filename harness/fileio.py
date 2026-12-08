"""Small filesystem helpers used by config/objective persistence.

Whole-file writes go through a temp file + :func:`os.replace` so an interrupted save
can never leave a half-written ``config.toml`` or objectives file behind.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def ensure_parent(path: Path) -> Path:
    """Create (and return) the parent directory of ``path``."""
    parent = path.parent
    if str(parent):
        parent.mkdir(parents=True, exist_ok=True)
    return parent


def atomic_write_text(path: Path, text: str, *, backup: bool = True) -> Path:
    """Write ``text`` to ``path`` atomically, optionally keeping a ``.bak`` of the old file."""
    path = Path(path)
    ensure_parent(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if backup and path.exists():
            try:
                path.replace(path.with_suffix(path.suffix + ".bak"))
            except OSError:
                # A failed backup must not abort the save.
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def read_text(path: Path) -> str:
    """Read UTF-8 text with a clear error when the file is missing."""
    path = Path(path)
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"File not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"File is not valid UTF-8 text: {path}") from exc
