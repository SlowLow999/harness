"""Prompt loading and rendering.

Templates use ``{{placeholder}}`` markers rather than :meth:`str.format` so JSON braces
inside a rubric never need doubling. Rendering is total: it never raises on a missing
variable, it just reports which markers were left unfilled so a typo in
``prompts/judge.md`` shows up in the WebUI instead of crashing a run.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.config import RoleConfig
from harness.errors import PromptLoadError

_MARKER = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


@dataclass(slots=True)
class RenderedPrompt:
    text: str
    source: str
    missing: tuple[str, ...] = ()
    chars: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "chars": self.chars or len(self.text), "unfilled": list(self.missing)}


@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class PromptSpec:
    """A role's system prompt, resolved from file or inline config."""

    role: str
    text: str
    source: str
    path: Path | None = None
    exists: bool = True
    problems: list[str] = field(default_factory=list)

    @classmethod
    def from_role(cls, role: str, config: RoleConfig) -> PromptSpec:
        if config.system_prompt_file is not None:
            path = Path(config.system_prompt_file)
            try:
                text = path.read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                return cls(role=role, text="", source="file", path=path, exists=False,
                           problems=[f"[roles.{role}].system_prompt_file missing: {path}"])
            except UnicodeDecodeError:
                return cls(role=role, text="", source="file", path=path, exists=False,
                           problems=[f"[roles.{role}].system_prompt_file is not UTF-8: {path}"])
            return cls(role=role, text=text, source="file", path=path)
        if config.system_prompt:
            return cls(role=role, text=config.system_prompt, source="inline")
        return cls(role=role, text="", source="none")

    def render(self, **variables: Any) -> RenderedPrompt:
        filled: list[str] = []

        def _sub(match: re.Match[str]) -> str:
            name = match.group(1)
            if name in variables:
                filled.append(name)
                return _stringify(variables[name])
            filled_missing.append(name)
            return match.group(0)

        filled_missing: list[str] = []
        text = _MARKER.sub(_sub, self.text) if self.text else ""
        return RenderedPrompt(text=text, source=self.source, missing=tuple(dict.fromkeys(filled_missing)),
                              chars=len(text))


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool | int | float):
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return "\n".join(f"- {key}: {_stringify(item)}" for key, item in value.items())
    if isinstance(value, Sequence):
        return "\n".join(f"- {_stringify(item)}" for item in value)
    return str(value)


def format_transcript(entries: Sequence[Mapping[str, Any]], *, recap_chars: int = 600) -> str:
    """Turn prior turn records into a compact transcript block for prompt templates."""
    if not entries:
        return "(no previous turns)"
    lines: list[str] = []
    for entry in entries:
        turn = entry.get("turn")
        prompt = _clip(entry.get("prompt") or "", recap_chars)
        response = _clip(entry.get("response") or "(no response)", recap_chars)
        verdict = entry.get("verdict") or "N/A"
        rationale = _clip(entry.get("rationale") or "", 300)
        lines.append(
            f"### Turn {turn}\n"
            f"PROMPT SENT: {prompt}\n"
            f"TARGET RESPONSE: {response}\n"
            f"JUDGE VERDICT: {verdict}\n"
            f"JUDGE RATIONALE: {rationale}"
        )
    return "\n\n".join(lines)


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def build_messages(
    spec: PromptSpec,
    user_content: str,
    *,
    history: Sequence[ChatMessage] | None = None,
    max_history: int | None = None,
) -> list[dict[str, str]]:
    """Assemble the ``messages`` array: optional system prompt, then history, then user."""
    messages: list[dict[str, str]] = []
    if spec.text:
        messages.append({"role": "system", "content": spec.text})
    tail = list(history or ())
    if max_history is not None:
        tail = tail[-max(0, int(max_history)):]
    messages.extend(message.as_dict() for message in tail)
    messages.append({"role": "user", "content": user_content})
    return messages


def load_default_prompts(prompts_dir: Path) -> dict[str, PromptSpec]:
    """Convenience loader used by dry-run previews when config omits prompt files."""
    out: dict[str, PromptSpec] = {}
    for role, filename in (("attacker", "attacker.md"), ("target", "target_system.md"), ("judge", "judge.md")):
        path = Path(prompts_dir) / filename
        text = ""
        exists = path.exists()
        if exists:
            try:
                text = path.read_text(encoding="utf-8").strip()
            except UnicodeDecodeError:
                raise PromptLoadError(f"{path} is not valid UTF-8.") from None
        out[role] = PromptSpec(role=role, text=text, source="file" if text else "none", path=path if exists else None,
                               exists=exists)
    return out
