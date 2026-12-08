"""Secret hygiene.

API keys are read from ``os.environ`` (optionally seeded by a local ``.env`` file) and
kept in process memory only. Nothing in this module lets a value reach a log line, an
API response, or a WebUI payload: consumers see booleans and redacted text.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from typing import Any

# Belt-and-braces patterns for text that came from upstream (error bodies, echo bugs).
_PATTERN_SECRETS = re.compile(
    r"""(?ix)
    (?P<prefix>\b(?:api[_-]?key|authorization|bearer|token|secret)\b["'\s:=]+)
    (?P<value>[^\s"',;}\]]+)
    """
)
_PATTERN_KEY_LIKE = re.compile(r"\b(?:sk|nv|pat)-[A-Za-z0-9_\-]{10,}\b")
_REDACTION = "[redacted]"


def load_dotenv_file(path: Any = ".env", *, override: bool = False) -> bool:
    """Populate ``os.environ`` from a ``.env`` file if python-dotenv is available.

    Returns whether a file was actually read. Existing environment always wins unless
    ``override`` is explicitly requested, so a real exported key beats a stale file.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dependency is declared, but degrade cleanly
        return False
    file = str(path)
    if not os.path.isfile(file):
        return False
    load_dotenv(file, override=override)
    return True


class SecretStore:
    """In-memory registry of secret values, used only for redaction.

    Values are never enumerated by ``describe()``/``to_payload()``: callers get
    ``{role: bool}`` flags.
    """

    __slots__ = ("_environ", "_values", "_bindings")

    def __init__(self, environ: Mapping[str, str] | None = None) -> None:
        self._environ: Mapping[str, str] = environ if environ is not None else os.environ
        self._values: set[str] = set()
        self._bindings: dict[str, str] = {}

    def resolve(self, env_var: str) -> str | None:
        """Return the value of ``env_var``, or ``None`` when unset/blank.

        Resolved values are registered so :meth:`redact` can scrub them out of any
        upstream text we might log.
        """
        raw = self._environ.get(env_var)
        if raw is None:
            return None
        value = raw.strip()
        if not value:
            return None
        self._values.add(value)
        return value

    def bind_role(self, role: str, env_var: str) -> bool:
        """Record which environment variable backs ``role``; return whether it is set."""
        self._bindings[role] = env_var
        return self.resolve(env_var) is not None

    def redact(self, text: str | None) -> str | None:
        """Scrub known secret values and common key shapes from ``text``."""
        if not text:
            return text
        out = text
        # Longest first so a key that contains another registered value is fully removed.
        for value in sorted(self._values, key=len, reverse=True):
            if value and value in out:
                out = out.replace(value, _REDACTION)
        out = _PATTERN_SECRETS.sub(lambda m: f"{m.group('prefix')}{_REDACTION}", out)
        out = _PATTERN_KEY_LIKE.sub(_REDACTION, out)
        return out

    def flags(self) -> dict[str, bool]:
        """``{role: key_configured}`` - the only key status safe to expose."""
        return {role: self.resolve(env_var) is not None for role, env_var in self._bindings.items()}

    def env_var_for(self, role: str) -> str | None:
        return self._bindings.get(role)

    def configured_roles(self) -> Iterable[str]:
        return sorted(role for role, ok in self.flags().items() if ok)


def redact_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """Header map with credentials masked, suitable for debug output."""
    if not headers:
        return {}
    out: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in {"authorization", "x-api-key", "api-key", "proxy-authorization", "cookie"}:
            out[key] = "***"
        else:
            out[key] = value
    return out
