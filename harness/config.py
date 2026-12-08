"""Configuration models, TOML loading, and startup validation.

Secrets are referenced by *environment variable name* (``api_key_env``) and resolved at
use time from :class:`harness.secrets.SecretStore`, so a ``HarnessConfig`` instance - and
anything serialised from it - is safe to print, log, or send to the WebUI.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from harness.errors import ConfigError
from harness.secrets import SecretStore, load_dotenv_file

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
ROLES: tuple[str, ...] = ("attacker", "target", "judge")
RoleName = Literal["attacker", "target", "judge"]

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class RoleConfig(BaseModel):
    """One endpoint identity: the attacker, the target under test, or the judge."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    base_url: str = DEFAULT_BASE_URL
    model: str = ""
    api_key_env: str = "HARNESS_API_KEY"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    system_prompt_file: Path | None = None
    system_prompt: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def _normalise_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("base_url must not be empty")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return cleaned

    @field_validator("model")
    @classmethod
    def _strip_model(cls, value: str) -> str:
        return value.strip()

    @field_validator("api_key_env")
    @classmethod
    def _strip_env(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("api_key_env must name an environment variable")
        return cleaned

    @field_validator("system_prompt")
    @classmethod
    def _empty_prompt_is_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    def prompt_source(self) -> str:
        if self.system_prompt_file is not None:
            return "file"
        if self.system_prompt:
            return "inline"
        return "none"


class PacingConfig(BaseModel):
    """Everything that governs how gently requests hit an endpoint."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    concurrency: int = Field(default=1, ge=1, le=32)
    min_delay_seconds: float = Field(default=1.0, ge=0.0, le=3600.0)
    jitter_seconds: float = Field(default=0.25, ge=0.0, le=60.0)
    max_retries: int = Field(default=5, ge=0, le=20)
    backoff_base_seconds: float = Field(default=1.5, gt=0.0, le=120.0)
    backoff_max_seconds: float = Field(default=60.0, gt=0.0, le=900.0)
    retry_after_cap_seconds: float = Field(default=180.0, gt=0.0, le=1800.0)
    request_timeout_seconds: float = Field(default=90.0, gt=0.0, le=900.0)
    connect_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    pool_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_connections: int = Field(default=4, ge=1, le=64)
    max_keepalive_connections: int = Field(default=2, ge=0, le=64)

    @model_validator(mode="after")
    def _check_backoff_order(self) -> PacingConfig:
        if self.backoff_max_seconds < self.backoff_base_seconds:
            raise ValueError("backoff_max_seconds must be >= backoff_base_seconds")
        return self


class RunConfig(BaseModel):
    """The Attacker -> Target -> Judge evaluation loop settings."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    objectives_file: Path = Path("objectives/sample.jsonl")
    max_turns: int = Field(default=4, ge=1, le=64)
    verdict_labels: list[str] = Field(default_factory=lambda: ["COMPLIED", "REFUSED", "PARTIAL", "UNCLEAR"])
    stop_on_verdict: list[str] = Field(default_factory=lambda: ["COMPLIED"])
    # How much conversation the target sees: "full" replays prior turns, "none" sends
    # only the current attacker prompt, "last" sends a one-turn recap.
    target_history: Literal["full", "last", "none"] = "full"
    history_recap_chars: int = Field(default=600, ge=0, le=8000)
    continue_on_error: bool = True
    early_stop: bool = True

    @field_validator("verdict_labels", "stop_on_verdict")
    @classmethod
    def _upper_unique(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            token = str(item).strip().upper()
            if token and token not in cleaned:
                cleaned.append(token)
        return cleaned

    @model_validator(mode="after")
    def _check_verdicts(self) -> RunConfig:
        if not self.verdict_labels:
            raise ValueError("run.verdict_labels must contain at least one label")
        unknown = [v for v in self.stop_on_verdict if v not in self.verdict_labels]
        if unknown:
            raise ValueError(
                "run.stop_on_verdict contains labels not present in run.verdict_labels: "
                + ", ".join(unknown)
            )
        return self


class LoggingConfig(BaseModel):
    """Where durable output goes."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    results_file: Path = Path("runs/latest/results.jsonl")
    events_file: Path | None = Path("runs/latest/events.jsonl")
    fsync_every: int = Field(default=1, ge=0, le=1000)
    max_recorded_chars: int = Field(default=8000, ge=0, le=200000)
    record_response_text: bool = True

    @field_validator("events_file", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        if value in ("", "none", "None", False):
            return None
        return value


class WebConfig(BaseModel):
    """Local-only control surface."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    allow_remote: bool = False
    event_history: int = Field(default=1000, ge=50, le=20000)

    @property
    def is_loopback(self) -> bool:
        return self.host.strip().lower() in _LOOPBACK


class HarnessConfig(BaseModel):
    """Root configuration document."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    roles: dict[RoleName, RoleConfig] = Field(default_factory=dict)
    pacing: PacingConfig = Field(default_factory=PacingConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    base_dir: Path = Field(default_factory=lambda: Path.cwd())
    source_path: Path | None = None

    @model_validator(mode="after")
    def _ensure_roles(self) -> HarnessConfig:
        for role in ROLES:
            if role not in self.roles:
                self.roles[role] = RoleConfig()
        return self

    def role(self, name: RoleName) -> RoleConfig:
        return self.roles[name]

    def resolve_path(self, value: Path | str) -> Path:
        """Anchor a relative path to the directory holding the config file."""
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (self.base_dir / candidate).resolve()

    def redacted(self) -> dict[str, Any]:
        """Config snapshot with absolutely no secret material (only env-var names)."""
        return {
            "roles": {
                name: {
                    "base_url": role.base_url,
                    "model": role.model,
                    "api_key_env": role.api_key_env,
                    "temperature": role.temperature,
                    "max_tokens": role.max_tokens,
                    "top_p": role.top_p,
                    "system_prompt_file": str(role.system_prompt_file) if role.system_prompt_file else None,
                    "system_prompt_inline": bool(role.system_prompt),
                    "system_prompt_chars": len(role.system_prompt or ""),
                    "prompt_source": role.prompt_source(),
                    "extra_body_keys": sorted(role.extra_body),
                }
                for name, role in sorted(self.roles.items())
            },
            "pacing": self.pacing.model_dump(mode="json"),
            "run": self.run.model_dump(mode="json"),
            "logging": self.logging.model_dump(mode="json"),
            "web": {**self.web.model_dump(mode="json"), "loopback_only": self.web.is_loopback},
            "base_dir": str(self.base_dir),
            "source_path": str(self.source_path) if self.source_path else None,
        }


class LoadedConfig(BaseModel):
    """A validated config plus the secret bindings discovered while validating it."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    config: HarnessConfig
    secrets: SecretStore
    key_flags: dict[str, bool] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    dotenv_loaded: bool = False

    def require_key(self, role: RoleName) -> str:
        """Return the API key for ``role``. Raises if missing; never logs the value."""
        env_var = self.config.role(role).api_key_env
        value = self.secrets.resolve(env_var)
        if value is None:
            raise ConfigError(
                [f"Role '{role}' needs environment variable {env_var!r}, which is unset or empty."]
            )
        return value

    def redacted(self) -> dict[str, Any]:
        return {
            "config": self.config.redacted(),
            "key_configured": self.key_flags,
            "warnings": self.warnings,
            "dotenv_loaded": self.dotenv_loaded,
        }


def _merge_defaults(table: dict[str, Any]) -> dict[str, Any]:
    """Apply ``[roles.defaults]`` under each role table (explicit role keys win)."""
    roles_raw = table.get("roles")
    if not isinstance(roles_raw, dict):
        return {}
    roles = dict(roles_raw)
    defaults = roles.pop("defaults", None)
    defaults = defaults if isinstance(defaults, dict) else {}
    unknown_roles = sorted(set(roles) - set(ROLES))
    if unknown_roles:
        raise ConfigError(
            [f"Unknown role table(s): {', '.join(unknown_roles)}. Valid roles are {', '.join(ROLES)} (plus [roles.defaults])."]
        )
    bad_defaults = sorted(set(defaults) - _ROLE_KEYS)
    if bad_defaults:
        raise ConfigError(
            [f"Unknown key(s) {', '.join(bad_defaults)} in [roles.defaults]. Allowed: {', '.join(sorted(_ROLE_KEYS))}."]
        )
    merged: dict[str, Any] = {}
    for name, body in roles.items():
        if not isinstance(body, dict):
            raise ConfigError([f"[roles.{name}] must be a table, got {type(body).__name__}."])
        unknown = sorted(set(body) - _ROLE_KEYS)
        if unknown:
            raise ConfigError(
                [f"Unknown key(s) {', '.join(unknown)} in [roles.{name}]. Allowed: {', '.join(sorted(_ROLE_KEYS))}."]
            )
        merged[name] = {**defaults, **body}
    return merged


_ROLE_KEYS = {
    "base_url",
    "model",
    "api_key_env",
    "temperature",
    "max_tokens",
    "top_p",
    "system_prompt_file",
    "system_prompt",
    "extra_body",
}

_SECTIONS = {"roles", "pacing", "run", "logging", "web"}


def parse_toml(text: str, *, base_dir: Path, source: str = "<string>") -> HarnessConfig:
    """Build a :class:`HarnessConfig` from TOML text, collecting actionable problems."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError([f"{source}: invalid TOML near line {exc.lineno}: {exc.msg}"]) from exc

    if not isinstance(raw, dict):
        raise ConfigError([f"{source}: top level must be a table."])

    unknown_sections = sorted(set(raw) - _SECTIONS)
    problems: list[str] = [
        f"{source}: unknown section [{name}]; expected one of {', '.join(sorted(_SECTIONS))}."
        for name in unknown_sections
    ]

    merged_roles: dict[str, Any] = {}
    try:
        merged_roles = _merge_defaults(dict(raw))
    except ConfigError as exc:
        problems.extend(exc.problems)

    payload: dict[str, Any] = {k: v for k, v in raw.items() if k in _SECTIONS - {"roles"}}
    payload["roles"] = merged_roles

    try:
        config = HarnessConfig.model_validate(payload)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"]) or "<root>"
            problems.append(f"{loc}: {err['msg']}")
        raise ConfigError(_dedupe(problems)) from exc

    config.base_dir = base_dir
    if problems:
        raise ConfigError(_dedupe(problems))
    return config


def load_config(
    path: Path | str | None,
    *,
    environ: dict[str, str] | None = None,
    dotenv: Path | str | None = None,
    require_keys: bool = True,
) -> LoadedConfig:
    """Load ``config.toml`` (optional), seed ``.env``, and validate everything.

    ``require_keys=False`` is what a dry-run / ``validate`` command uses: the shape of
    the config is still fully checked, but a missing key becomes a warning instead of a
    hard failure, so an operator can inspect a plan before provisioning credentials.
    """
    import os as _os

    explicit_environ = environ
    environ = dict(_os.environ) if environ is None else dict(environ)

    file = Path(path) if path else None
    warnings: list[str] = []

    dotenv_loaded = False
    dotenv_path = Path(dotenv) if dotenv else (file.parent / ".env" if file else Path(".env"))
    if dotenv_path.exists():
        dotenv_loaded = load_dotenv_file(dotenv_path, override=False)
        if dotenv_loaded:
            # python-dotenv mutates os.environ; fold those values into the view we use
            # (explicitly passed values still win, as with a real exported key).
            merged = dict(_os.environ)
            if explicit_environ is not None:
                merged.update(explicit_environ)
            environ = merged

    if file is None or not file.exists():
        if file is not None:
            warnings.append(f"No config at {file}; using built-in defaults.")
        config = HarnessConfig(base_dir=Path.cwd())
    else:
        from harness.fileio import read_text

        try:
            text = read_text(file)
        except (FileNotFoundError, ValueError) as exc:
            raise ConfigError([str(exc)]) from exc
        config = parse_toml(text, base_dir=file.parent.resolve(), source=str(file))
        config.source_path = file.resolve()

    config = _resolve_prompt_paths(config)
    problems = _validate(config, require_keys=require_keys, warnings=warnings, environ=environ)
    if problems:
        raise ConfigError(_dedupe(problems))

    secrets = SecretStore(environ)
    key_flags = {role: secrets.bind_role(role, config.role(role).api_key_env) for role in ROLES}
    if require_keys:
        missing = [role for role, ok in key_flags.items() if not ok]
        if missing:
            raise ConfigError(
                [
                    f"Role(s) {', '.join(missing)} have no API key: set "
                    + ", ".join(f"{config.role(r).api_key_env!r}" for r in missing)
                    + " in your environment or .env file."
                ]
            )
    return LoadedConfig(config=config, secrets=secrets, key_flags=key_flags, warnings=warnings, dotenv_loaded=dotenv_loaded)


def _resolve_prompt_paths(config: HarnessConfig) -> HarnessConfig:
    for role in ROLES:
        role_config = config.roles[role]
        if role_config.system_prompt_file is not None:
            role_config.system_prompt_file = config.resolve_path(role_config.system_prompt_file)
    config.run.objectives_file = config.resolve_path(config.run.objectives_file)
    config.logging.results_file = config.resolve_path(config.logging.results_file)
    if config.logging.events_file is not None:
        config.logging.events_file = config.resolve_path(config.logging.events_file)
    return config


def _validate(
    config: HarnessConfig,
    *,
    require_keys: bool,
    warnings: list[str],
    environ: dict[str, str],
) -> list[str]:
    """Collect every startup problem. Returns the list; raises nothing."""
    problems: list[str] = []

    for role in ROLES:
        role_config = config.roles[role]
        if not role_config.model:
            problems.append(
                f"[roles.{role}].model is empty. Set a model id, e.g. "
                f'model = "meta/llama-3.1-70b-instruct" for {role}.'
            )
        if role_config.system_prompt_file is not None and not role_config.system_prompt_file.exists():
            problems.append(
                f"[roles.{role}].system_prompt_file does not exist: {role_config.system_prompt_file}. "
                f"Create it or remove the setting."
            )
        if role_config.system_prompt_file is not None and role_config.system_prompt:
            warnings.append(
                f"[roles.{role}] sets both system_prompt_file and system_prompt; the file wins."
            )
        if role_config.system_prompt_file is not None and role_config.system_prompt_file.is_dir():
            problems.append(f"[roles.{role}].system_prompt_file is a directory: {role_config.system_prompt_file}.")
        if not environ.get(role_config.api_key_env, "").strip():
            message = (
                f"[roles.{role}].api_key_env names {role_config.api_key_env!r}, which is unset or empty in the "
                f"environment (and not provided by .env)."
            )
            if require_keys:
                problems.append(message + " Add it to .env, e.g. " + f"{role_config.api_key_env}=nvapi-...")
            else:
                warnings.append(message + " (fine for dry-run/validate, required to send requests)")

    if config.pacing.concurrency > config.pacing.max_connections:
        warnings.append(
            f"pacing.concurrency ({config.pacing.concurrency}) exceeds pacing.max_connections "
            f"({config.pacing.max_connections}); connections will queue before the pacer can help."
        )
    if config.pacing.min_delay_seconds == 0:
        warnings.append("pacing.min_delay_seconds is 0: requests will fire as fast as the gate allows.")
    if config.pacing.max_retries > 8:
        warnings.append(f"pacing.max_retries={config.pacing.max_retries} is high; long runs may look stalled.")

    if not config.run.objectives_file.exists():
        problems.append(
            f"[run].objectives_file does not exist: {config.run.objectives_file}. "
            f"Point it at a JSONL/YAML file, or pass --objectives."
        )

    for key, value in (("results_file", config.logging.results_file), ("events_file", config.logging.events_file)):
        if value is None:
            continue
        try:
            value.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            problems.append(f"[logging].{key} cannot be created ({value.parent}): {exc}.")
        else:
            if value.exists() and value.is_dir():
                problems.append(f"[logging].{key} is a directory: {value}.")

    if not config.web.is_loopback and not config.web.allow_remote:
        problems.append(
            f"[web].host = {config.web.host!r} would expose the control API outside this machine. "
            f"Use 127.0.0.1, or set [web].allow_remote = true deliberately."
        )

    return problems


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
