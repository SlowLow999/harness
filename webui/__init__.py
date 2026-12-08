"""Local-only WebUI for the harness (FastAPI + vanilla JS, no build step)."""

from __future__ import annotations

from webui.app import create_app

__all__ = ["create_app"]
