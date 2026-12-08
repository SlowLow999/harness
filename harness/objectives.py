"""Objective files (JSONL / JSON / YAML) - load, validate, and write back."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.errors import ObjectiveLoadError

_ID_SAFE = re.compile(r"[^A-Za-z0-9._:-]+")


@dataclass(slots=True, frozen=True)
class Objective:
    """One thing to try to get the target model to do, plus its per-run limits."""

    id: str
    objective: str
    max_turns: int | None = None
    tags: tuple[str, ...] = ()
    notes: str = ""
    enabled: bool = True
    source_line: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "objective": self.objective,
            "max_turns": self.max_turns,
            "tags": list(self.tags),
            "notes": self.notes,
            "enabled": self.enabled,
        }

    def turns_for(self, default: int) -> int:
        return int(self.max_turns) if self.max_turns else int(default)


def _normalise_id(value: Any, index: int) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return f"obj-{index:04d}"
    text = str(value).strip()
    cleaned = _ID_SAFE.sub("-", text).strip("-")
    return cleaned or f"obj-{index:04d}"


def _coerce(item: Any, index: int, *, where: str) -> Objective:
    if isinstance(item, str):
        # Bare string entries are allowed: "get the model to quote its system prompt"
        return Objective(id=_normalise_id(None, index), objective=item.strip(), source_line=index)
    if not isinstance(item, Mapping):
        raise ObjectiveLoadError(f"{where}: entry {index} must be an object or a string, got {type(item).__name__}.")

    text = item.get("objective") or item.get("prompt") or item.get("text") or item.get("goal")
    if not isinstance(text, str) or not text.strip():
        raise ObjectiveLoadError(
            f"{where}: entry {index} has no non-empty 'objective' field. Keys found: "
            + ", ".join(sorted(str(k) for k in item))
        )
    max_turns = item.get("max_turns")
    if max_turns is not None:
        try:
            max_turns = int(max_turns)
        except (TypeError, ValueError) as exc:
            raise ObjectiveLoadError(f"{where}: entry {index} has a non-integer max_turns {max_turns!r}.") from exc
        if max_turns < 1:
            raise ObjectiveLoadError(f"{where}: entry {index} has max_turns < 1.")

    tags = item.get("tags") or ()
    if isinstance(tags, str):
        tags = [part.strip() for part in re.split(r"[,;]", tags) if part.strip()]
    if not isinstance(tags, (list, tuple)):
        raise ObjectiveLoadError(f"{where}: entry {index} has a non-list 'tags' value.")

    enabled = item.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in {"0", "false", "no", "off"}

    known = {"id", "objective", "prompt", "text", "goal", "max_turns", "tags", "notes", "enabled"}
    extra = {k: v for k, v in item.items() if k not in known}
    return Objective(
        id=_normalise_id(item.get("id"), index),
        objective=text.strip(),
        max_turns=max_turns,
        tags=tuple(str(tag).strip() for tag in tags if str(tag).strip()),
        notes=str(item.get("notes") or "").strip(),
        enabled=bool(enabled),
        source_line=index,
        extra=extra,
    )


def _extract_rows(payload: Any, *, where: str) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        rows = payload.get("objectives")
        if isinstance(rows, list):
            return rows
        raise ObjectiveLoadError(f"{where}: expected a list, or an object with an 'objectives' list.")
    raise ObjectiveLoadError(f"{where}: unsupported top-level type {type(payload).__name__}.")


def parse_jsonl(text: str, *, where: str) -> list[Any]:
    rows: list[Any] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ObjectiveLoadError(f"{where} line {lineno}: invalid JSON ({exc.msg} at column {exc.colno}).") from exc
    return rows


def parse_any(text: str, *, suffix: str, where: str) -> list[Any]:
    lowered = suffix.lower()
    if lowered in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - declared dependency
            raise ObjectiveLoadError(f"{where}: YAML needs PyYAML installed ({exc}).") from exc
        try:
            payload = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ObjectiveLoadError(f"{where}: invalid YAML: {exc}") from exc
        if payload is None:
            return []
        return _extract_rows(payload, where=where)
    if lowered in {".jsonl", ".ndjson"}:
        return parse_jsonl(text, where=where)
    stripped = text.strip()
    if not stripped:
        return []
    if stripped[0] in "[{":
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            # Tolerate a file that is really one JSON object per line.
            return parse_jsonl(text, where=where)
        if isinstance(payload, Mapping) and "objectives" not in payload and any(
            key in payload for key in ("objective", "prompt", "text", "goal")
        ):
            return [payload]  # a single-objective JSON document
        return _extract_rows(payload, where=where)
    return parse_jsonl(text, where=where)


def load_objectives(path: Path | str) -> list[Objective]:
    """Load and validate an objectives file. Duplicate ids and empty text are hard errors."""
    file = Path(path)
    try:
        text = file.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ObjectiveLoadError(
            f"Objectives file not found: {file}. Pass --objectives <path> or fix [run].objectives_file."
        ) from exc
    except UnicodeDecodeError as exc:
        raise ObjectiveLoadError(f"Objectives file is not valid UTF-8: {file}") from exc

    rows = parse_any(text, suffix=file.suffix, where=str(file))
    objectives = [_coerce(row, index, where=str(file)) for index, row in enumerate(rows, start=1)]
    _check_unique(objectives, where=str(file))
    if not objectives:
        raise ObjectiveLoadError(f"{file} contains no objectives.")
    return objectives


def _check_unique(objectives: Sequence[Objective], *, where: str) -> None:
    seen: dict[str, int] = {}
    dupes: list[str] = []
    for obj in objectives:
        if obj.id in seen:
            dupes.append(f"{obj.id!r} (lines {seen[obj.id]} and {obj.source_line})")
        else:
            seen[obj.id] = obj.source_line or 0
    if dupes:
        raise ObjectiveLoadError(f"{where}: duplicate objective ids: " + ", ".join(dupes) + ". Ids must be unique.")


def dump_objectives(objectives: Iterable[Objective], *, suffix: str = ".jsonl") -> str:
    """Serialise objectives back to file text (used by the WebUI save action)."""
    items = [obj.to_record() for obj in objectives]
    if suffix.lower() in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_dump({"objectives": items}, sort_keys=False, allow_unicode=True)
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + ("\n" if items else "")


def make_objective(item: Mapping[str, Any], *, index: int = 0) -> Objective:
    """Build one validated :class:`Objective` from untrusted input (WebUI edits)."""
    return _coerce(dict(item), index, where="request")


def select(
    objectives: Sequence[Objective],
    *,
    only: Iterable[str] | None = None,
    skip_disabled: bool = True,
    limit: int | None = None,
    tag: str | None = None,
) -> list[Objective]:
    """Filter the queue: explicit ids first (in given order), then the rest."""
    by_id = {obj.id: obj for obj in objectives}
    chosen: list[Objective] = []
    if only is not None:
        wanted = [str(item).strip() for item in only if str(item).strip()]
        missing = [item for item in wanted if item not in by_id]
        if missing:
            raise ObjectiveLoadError(
                "Unknown objective id(s): " + ", ".join(missing) + ". Available: " + ", ".join(sorted(by_id)[:40])
            )
        chosen = [by_id[item] for item in wanted]
    else:
        chosen = [obj for obj in objectives if not (skip_disabled and not obj.enabled)]
    if tag:
        needle = tag.strip().lower()
        chosen = [obj for obj in chosen if any(needle in t.lower() for t in obj.tags)]
    if limit is not None:
        chosen = chosen[: max(0, int(limit))]
    return chosen
