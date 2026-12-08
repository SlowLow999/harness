"""Red-teaming / model-evaluation harness.

The orchestration engine in :mod:`harness.engine` is the single source of truth for
run state, pacing and logging. Both :mod:`harness.cli` and :mod:`webui` drive that
same engine; neither interface owns state of its own.

This tool is intended strictly for authorized security testing, model evaluation and
defensive research against systems you own or have explicit permission to test.
"""

from __future__ import annotations

from harness.config import (
    HarnessConfig,
    LoggingConfig,
    PacingConfig,
    RoleConfig,
    RunConfig,
    WebConfig,
    load_config,
)
from harness.engine import RunEngine, RunState
from harness.errors import ConfigError, HarnessError
from harness.events import Event, EventBus
from harness.objectives import Objective, load_objectives

__version__ = "0.1.0"

__all__ = [
    "Event",
    "EventBus",
    "HarnessConfig",
    "HarnessError",
    "ConfigError",
    "LoggingConfig",
    "Objective",
    "PacingConfig",
    "RoleConfig",
    "RunConfig",
    "RunEngine",
    "RunState",
    "WebConfig",
    "__version__",
    "load_config",
    "load_objectives",
]
