"""Typed exceptions for the harness.

Every error that can surface during a long run is classified as either *transient*
(worth retrying gently) or *permanent* (retrying will only hammer the endpoint).
"""

from __future__ import annotations

from typing import Any


class HarnessError(Exception):
    """Base class for every error raised by the harness."""


class ConfigError(HarnessError):
    """Invalid or incomplete configuration.

    ``problems`` carries one actionable message per issue so operators can fix a
    config in a single pass instead of discovering problems one crash at a time.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems: list[str] = list(problems)
        super().__init__("Configuration is not usable:\n  - " + "\n  - ".join(self.problems))


class SecretMissingError(ConfigError):
    """A required environment variable holding an API key is absent or empty."""

    def __init__(self, env_var: str, role: str | None = None) -> None:
        self.env_var = env_var
        self.role = role
        where = f" for role '{role}'" if role else ""
        super().__init__(
            [
                f"Environment variable {env_var!r}{where} is not set or empty. "
                f"Add `{env_var}=...` to .env (never to config.toml) or export it, "
                f"or point that role at another variable with `api_key_env`."
            ]
        )


class ObjectiveLoadError(HarnessError):
    """Objectives file is missing, unreadable, or structurally invalid."""


class PromptLoadError(HarnessError):
    """A prompt file is missing or could not be rendered."""


class APIError(HarnessError):
    """An error observed while calling an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        message: str,
        *,
        role: str | None = None,
        status_code: int | None = None,
        attempts: int = 0,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.role = role
        self.status_code = status_code
        self.attempts = attempts
        self.detail = detail

    def as_record(self) -> dict[str, Any]:
        """Serialisable description that is safe to write to logs.

        Never include headers or secret values here; ``detail`` is always
        pre-redacted by the caller.
        """
        return {
            "error_type": type(self).__name__,
            "message": str(self),
            "role": self.role,
            "status_code": self.status_code,
            "attempts": self.attempts,
            "detail": self.detail,
        }


class TransientAPIError(APIError):
    """Retryable: 429, 5xx, timeouts, connection resets."""


class RateLimitedError(TransientAPIError):
    """HTTP 429 with an optional server-provided Retry-After delay."""

    def __init__(self, message: str, *, retry_after: float | None = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class PermanentAPIError(APIError):
    """Non-retryable: authentication, bad request shape, unknown model."""


class MalformedResponseError(TransientAPIError):
    """A 200 response that does not contain a usable chat completion."""


class RetriesExhaustedError(HarnessError):
    """Every attempt for one logical request failed; the run continues elsewhere."""

    def __init__(self, message: str, *, cause: APIError | None = None) -> None:
        super().__init__(message)
        self.cause = cause


class RoleOutputError(HarnessError):
    """A role returned empty or unusable text."""

    def __init__(self, role: str, message: str) -> None:
        super().__init__(f"{role} role returned unusable output: {message}")
        self.role = role


class EngineError(HarnessError):
    """Base class for orchestration errors."""


class InvalidTransitionError(EngineError):
    """A requested state change is not legal for the current run state."""

    def __init__(self, current: str, requested: str) -> None:
        super().__init__(f"Cannot {requested} while run state is '{current}'.")
        self.current = current
        self.requested = requested


class AlreadyRunningError(EngineError):
    """A run is already in flight; stop or wait for it first."""
