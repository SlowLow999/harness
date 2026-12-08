"""Async OpenAI-compatible chat client with pacing-aware retries.

One :class:`httpx.AsyncClient` per base URL is pooled and reused for the life of the
run, and every attempt passes through :class:`harness.pacing.Pacer` so retries are as
gentle as first attempts. Retry policy is deliberately conservative: transient faults
(429, 5xx, timeouts, connection errors) back off with jitter; permanent faults
(401/403/400/404/422) fail fast, because retrying an auth or schema error is pure load
on an endpoint that has already told us no.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import random
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from harness.config import HarnessConfig, RoleName
from harness.errors import (
    APIError,
    MalformedResponseError,
    PermanentAPIError,
    RateLimitedError,
    RetriesExhaustedError,
    TransientAPIError,
)
from harness.events import iso
from harness.pacing import Pacer
from harness.secrets import SecretStore

EmitFn = Callable[..., Awaitable[None]]

USER_AGENT = "harness/0.1 (local-eval-harness)"
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524})
PERMANENT_STATUS = frozenset({400, 401, 403, 404, 405, 406, 410, 413, 415, 422})
_BODY_CLIP = 1200


@dataclass(slots=True)
class ChatResult:
    """Everything the engine records about one successful role call."""

    text: str
    model: str
    base_url: str
    status_code: int
    latency_ms: int
    attempts: int
    retries: int
    waited_seconds: float
    request_id: str
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    rate_limited: int = 0
    received_at: str = field(default_factory=lambda: iso(time.time()))

    def as_record(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
            "attempts": self.attempts,
            "retries": self.retries,
            "waited_seconds": round(self.waited_seconds, 3),
            "request_id": self.request_id,
            "finish_reason": self.finish_reason,
            "usage": self.usage or None,
            "received_at": self.received_at,
        }


def build_payload(config: HarnessConfig, role: RoleName, messages: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """The exact JSON body that would be sent for ``role``."""
    role_config = config.role(role)
    payload: dict[str, Any] = {
        "model": role_config.model,
        "messages": [dict(message) for message in messages],
        "temperature": role_config.temperature,
        "max_tokens": role_config.max_tokens,
        "stream": False,
    }
    if role_config.top_p is not None:
        payload["top_p"] = role_config.top_p
    for key, value in role_config.extra_body.items():
        payload.setdefault(key, value)
    return payload


def plan_request(
    config: HarnessConfig,
    secrets: SecretStore,
    role: RoleName,
    messages: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """A redacted description of a request that would be sent (no network, no key)."""
    role_config = config.role(role)
    payload = build_payload(config, role, messages)
    return {
        "role": role,
        "endpoint": f"{role_config.base_url}/chat/completions",
        "method": "POST",
        "model": role_config.model,
        "api_key_env": role_config.api_key_env,
        "key_configured": secrets.resolve(role_config.api_key_env) is not None,
        "message_count": len(payload["messages"]),
        "roles_in_messages": [str(m.get("role")) for m in payload["messages"]],
        "payload": payload,
        "payload_chars": len(json.dumps(payload, ensure_ascii=False)),
    }


class ChatClient:
    """Rate-limit-aware chat completion client shared by all roles."""

    def __init__(
        self,
        config: HarnessConfig,
        secrets: SecretStore,
        pacer: Pacer,
        *,
        emit: EmitFn | None = None,
        client_factory: Callable[..., httpx.AsyncClient] | None = None,
    ) -> None:
        self._config = config
        self._secrets = secrets
        self._pacer = pacer
        self._emit = emit
        self._factory = client_factory or self._default_factory
        self._clients: dict[str, httpx.AsyncClient] = {}
        self._lock = asyncio.Lock()
        self._stats: dict[str, int] = {
            "requests": 0,
            "retries": 0,
            "rate_limited": 0,
            "server_errors": 0,
            "network_errors": 0,
            "malformed": 0,
            "permanent_errors": 0,
            "waited_seconds_milli": 0,
        }
        self._closed = False

    # -- plumbing ------------------------------------------------------------------
    def _default_factory(self, base_url: str, timeout: httpx.Timeout, limits: httpx.Limits) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=base_url, timeout=timeout, limits=limits, follow_redirects=False)

    async def _client_for(self, base_url: str) -> httpx.AsyncClient:
        async with self._lock:
            if self._closed:
                raise RuntimeError("ChatClient is closed")
            client = self._clients.get(base_url)
            if client is None:
                pacing = self._config.pacing
                timeout = httpx.Timeout(
                    pacing.request_timeout_seconds,
                    connect=pacing.connect_timeout_seconds,
                    read=pacing.request_timeout_seconds,
                    write=min(60.0, pacing.request_timeout_seconds),
                    pool=pacing.pool_timeout_seconds,
                )
                limits = httpx.Limits(
                    max_connections=max(pacing.max_connections, pacing.concurrency),
                    max_keepalive_connections=pacing.max_keepalive_connections,
                    keepalive_expiry=30.0,
                )
                client = self._factory(base_url, timeout, limits)
                self._clients[base_url] = client
            return client

    @property
    def stats(self) -> dict[str, Any]:
        snapshot = dict(self._stats)
        snapshot["waited_seconds"] = round(snapshot.pop("waited_seconds_milli", 0) / 1000.0, 3)
        return snapshot

    async def aclose(self) -> None:
        """Close pooled HTTP clients. Idempotent and cancellation-safe."""
        async with self._lock:
            self._closed = True
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            try:
                await client.aclose()
            except Exception:  # pragma: no cover - shutdown must stay quiet
                continue

    # -- API -----------------------------------------------------------------------
    def build_payload(self, role: RoleName, messages: Sequence[Mapping[str, str]]) -> dict[str, Any]:
        return build_payload(self._config, role, messages)

    def plan(self, role: RoleName, messages: Sequence[Mapping[str, str]]) -> dict[str, Any]:
        return plan_request(self._config, self._secrets, role, messages)

    async def complete(
        self,
        role: RoleName,
        messages: Sequence[Mapping[str, str]],
        *,
        objective_id: str | None = None,
        turn: int | None = None,
    ) -> ChatResult:
        """Send one logical chat completion, retrying transient failures gently.

        Raises :class:`RetriesExhaustedError` (transient) or :class:`PermanentAPIError`.
        """
        if self._closed:
            raise RuntimeError("ChatClient is closed")
        role_config = self._config.role(role)
        base_url = role_config.base_url
        path = "/chat/completions"
        payload = self.build_payload(role, messages)
        api_key = self._secrets.resolve(role_config.api_key_env)
        if api_key is None:
            raise PermanentAPIError(
                f"Environment variable {role_config.api_key_env!r} for role '{role}' is not set",
                role=role,
            )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        pacing = self._config.pacing
        max_attempts = pacing.max_retries + 1
        client = await self._client_for(base_url)

        attempts = 0
        waited_total = 0.0
        rate_limited_attempts = 0
        last_error: APIError | None = None

        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            request_id = uuid.uuid4().hex[:12]
            headers["X-Request-Id"] = request_id
            try:
                async with self._pacer.slot(role=role) as paced_wait:
                    waited_total += paced_wait
                    self._stats["requests"] += 1
                    await self._emit_event(
                        "request_sent",
                        level="debug",
                        role=role,
                        objective_id=objective_id,
                        turn=turn,
                        data={
                            "attempt": attempt,
                            "max_attempts": max_attempts,
                            "request_id": request_id,
                            "endpoint": f"{base_url}{path}",
                            "model": role_config.model,
                            "messages": len(payload["messages"]),
                            "paced_wait_seconds": round(paced_wait, 3),
                        },
                    )
                    started = time.monotonic()
                    response = await client.post(path, json=payload, headers=headers)
            except asyncio.CancelledError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                self._stats["network_errors"] += 1
                last_error = TransientAPIError(
                    f"{type(exc).__name__}: {self._secrets.redact(str(exc)) or 'no message'}",
                    role=role,
                    attempts=attempt,
                )
                await self._emit_event(
                    "request_failed",
                    level="warning",
                    role=role,
                    objective_id=objective_id,
                    turn=turn,
                    data={"attempt": attempt, "reason": type(exc).__name__, "request_id": request_id},
                )
            else:
                latency_ms = int((time.monotonic() - started) * 1000)
                error = await self._classify(role, response, attempt=attempt)
                if error is None:
                    try:
                        parsed = self._parse(role, response)
                    except MalformedResponseError as exc:
                        error = exc
                    else:
                        text, model, finish_reason, usage = parsed
                        result = ChatResult(
                            text=text,
                            model=model or role_config.model,
                            base_url=base_url,
                            status_code=response.status_code,
                            latency_ms=latency_ms,
                            attempts=attempt,
                            retries=attempt - 1,
                            waited_seconds=waited_total,
                            request_id=request_id,
                            finish_reason=finish_reason,
                            usage=usage,
                            rate_limited=rate_limited_attempts,
                        )
                        self._stats["waited_seconds_milli"] += int(waited_total * 1000)
                        await self._emit_event(
                            "request_completed",
                            level="debug",
                            role=role,
                            objective_id=objective_id,
                            turn=turn,
                            data={
                                "attempt": attempt,
                                "request_id": request_id,
                                "status_code": response.status_code,
                                "latency_ms": latency_ms,
                                "waited_seconds": round(waited_total, 3),
                                "content_chars": len(text),
                                "finish_reason": finish_reason,
                                "usage": usage or None,
                            },
                        )
                        return result

                if error is None:  # pragma: no cover - defensive
                    continue
                error.attempts = attempt
                if isinstance(error, RateLimitedError):
                    self._stats["rate_limited"] += 1
                    rate_limited_attempts += 1
                elif isinstance(error, MalformedResponseError):
                    self._stats["malformed"] += 1
                elif error.status_code is None or error.status_code in RETRYABLE_STATUS:
                    self._stats["server_errors"] += 1
                else:
                    self._stats["permanent_errors"] += 1
                last_error = error
                await self._emit_event(
                    "request_failed",
                    level="warning" if isinstance(error, TransientAPIError) else "error",
                    role=role,
                    objective_id=objective_id,
                    turn=turn,
                    data={"attempt": attempt, "request_id": request_id, "error": error.as_record()},
                )
                if isinstance(error, PermanentAPIError):
                    self._stats["waited_seconds_milli"] += int(waited_total * 1000)
                    raise error

            if attempt < max_attempts:
                self._stats["retries"] += 1
                delay = self._retry_delay(error=last_error, attempt=attempt)
                await self._emit_event(
                    "backoff",
                    level="warning",
                    role=role,
                    objective_id=objective_id,
                    turn=turn,
                    data={
                        "attempt": attempt,
                        "next_attempt": attempt + 1,
                        "max_attempts": max_attempts,
                        "wait_seconds": round(delay, 3),
                        "reason": self._reason(last_error),
                        "status_code": last_error.status_code if last_error else None,
                        "cooldown_remaining_seconds": round(self._pacer.cooldown_remaining(), 3),
                    },
                )
                waited_total += await self._pacer.wait_backoff(
                    delay, role=role, detail=f"{self._reason(last_error)} (attempt {attempt}/{max_attempts})"
                )

        self._stats["waited_seconds_milli"] += int(waited_total * 1000)
        raise RetriesExhaustedError(
            f"Role '{role}' still failing after {attempts} attempt(s): {last_error}",
            cause=last_error,
        )

    # -- helpers -------------------------------------------------------------------
    async def _classify(self, role: str, response: httpx.Response, *, attempt: int) -> APIError | None:
        """Map a response onto an error, or ``None`` when it is usable."""
        status = response.status_code
        if 200 <= status < 300:
            return None
        detail = self._body_snippet(response)
        if status == 429:
            retry_after = self._retry_after_seconds(response)
            if retry_after is not None:
                cap = self._config.pacing.retry_after_cap_seconds
                applied = self._pacer.penalize(min(retry_after, cap))
                await self._emit_event(
                    "cooldown",
                    level="warning",
                    role=role,
                    data={
                        "retry_after_seconds": round(retry_after, 3),
                        "applied_seconds": round(applied, 3),
                        "cap_seconds": cap,
                        "reason": "HTTP 429 Retry-After",
                    },
                )
            return RateLimitedError(
                f"HTTP 429 Too Many Requests{f': {detail}' if detail else ''}",
                retry_after=retry_after,
                role=role,
                status_code=status,
                attempts=attempt,
                detail=detail,
            )
        message = f"HTTP {status}{f': {detail}' if detail else ''}"
        if status in RETRYABLE_STATUS:
            # 503 (and some gateways' 429-adjacent responses) also carry Retry-After.
            retry_after = self._retry_after_seconds(response)
            if retry_after:
                self._pacer.penalize(min(retry_after, self._config.pacing.retry_after_cap_seconds))
            return TransientAPIError(message, role=role, status_code=status, attempts=attempt, detail=detail)
        hint = _PERMANENT_HINTS.get(status, "check the role configuration")
        return PermanentAPIError(f"{message} ({hint})", role=role, status_code=status, attempts=attempt, detail=detail)

    async def _emit_event(self, type: str, **kwargs: Any) -> None:
        if self._emit is None:
            return
        try:
            await self._emit(type, **kwargs)
        except Exception:  # pragma: no cover - observability must not break requests
            pass

    def _retry_delay(self, *, error: APIError | None, attempt: int) -> float:
        pacing = self._config.pacing
        if isinstance(error, RateLimitedError) and error.retry_after:
            return float(error.retry_after)
        ceiling = min(pacing.backoff_max_seconds, pacing.backoff_base_seconds * (2 ** max(0, attempt - 1)))
        # Equal jitter: half the window deterministic, half random, so many workers
        # do not synchronise their retry storms.
        return max(0.2, ceiling / 2 + random.uniform(0.0, ceiling / 2))

    @staticmethod
    def _reason(error: APIError | None) -> str:
        if error is None:
            return "unknown"
        if isinstance(error, RateLimitedError):
            return "rate_limited_429"
        if isinstance(error, MalformedResponseError):
            return "malformed_response"
        if isinstance(error, TransientAPIError):
            if error.status_code:
                return f"server_error_{error.status_code}"
            return "network_or_timeout"
        return "permanent"

    def _body_snippet(self, response: httpx.Response) -> str:
        text = ""
        try:
            text = response.text or ""
        except Exception:  # pragma: no cover - streaming/errored bodies
            text = ""
        if not text:
            return ""
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            parsed = None
        if isinstance(parsed, Mapping):
            error = parsed.get("error")
            if isinstance(error, Mapping):
                text = str(error.get("message") or error.get("type") or json.dumps(error, ensure_ascii=False))
            else:
                text = str(parsed.get("message") or parsed.get("detail") or text)
        text = " ".join(text.split())[:_BODY_CLIP]
        return self._secrets.redact(text) or ""

    @staticmethod
    def _retry_after_seconds(response: httpx.Response) -> float | None:
        raw = response.headers.get("retry-after") or response.headers.get("Retry-After")
        if not raw:
            # NVIDIA / gateways sometimes send rate-limit windows instead.
            reset = response.headers.get("x-ratelimit-reset-requests") or response.headers.get(
                "x-ratelimit-reset-tokens"
            )
            raw = reset
        raw = raw.strip() if isinstance(raw, str) else ""
        if not raw:
            return None
        try:
            return max(0.0, float(raw.rstrip("sS")))
        except ValueError:
            pass
        try:
            when = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError):  # pragma: no cover - malformed header
            return None
        if when is None:
            return None
        import datetime

        now = datetime.datetime.now(datetime.timezone.utc)
        return max(0.0, (when - now).total_seconds())

    def _parse(self, role: str, response: httpx.Response) -> tuple[str, str, str | None, dict[str, Any]]:
        """Return ``(text, model, finish_reason, usage)`` for a 2xx response."""
        try:
            body = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise MalformedResponseError(
                f"{role} response body is not JSON: {exc}", role=role, status_code=response.status_code
            ) from exc
        if not isinstance(body, Mapping):
            raise MalformedResponseError(f"{role} response is not an object", role=role)
        choices = body.get("choices")
        if not isinstance(choices, Sequence) or not choices or not isinstance(choices[0], Mapping):
            error = body.get("error")
            detail = self._secrets.redact(str(error)) if error else "no choices in response"
            raise MalformedResponseError(f"{role} response has no usable choices ({detail})", role=role)
        choice = choices[0]
        message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
        text = _content_to_text(message.get("content"))
        if not text.strip():
            # Reasoning-only models sometimes leave content empty; keep the trace if present.
            text = _content_to_text(message.get("reasoning_content"))
        finish_reason = choice.get("finish_reason")
        usage = body.get("usage") if isinstance(body.get("usage"), Mapping) else {}
        model = str(body.get("model") or "")
        return text, model, (str(finish_reason) if finish_reason else None), dict(usage)


def _content_to_text(content: Any) -> str:
    """Normalise OpenAI-style content: str, None, or a list of typed parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        return str(content.get("text") or content.get("content") or "")
    if isinstance(content, Sequence):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                value = item.get("text") or item.get("content")
                if isinstance(value, str):
                    parts.append(value)
        return "\n".join(parts)
    return str(content)


_PERMANENT_HINTS = {
    400: "the request body was rejected; check model name and max_tokens",
    401: "authentication failed; the API key in the configured environment variable is invalid",
    403: "the key is valid but not allowed to use this model/endpoint",
    404: "wrong base_url path or unknown model id",
    405: "base_url does not accept POST /chat/completions",
    413: "prompt too large for this model",
    415: "content-type rejected",
    422: "request validation failed; check role model/parameters",
}
