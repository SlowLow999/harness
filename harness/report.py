"""Run summaries computed from durable records.

The summary is derived from the results file, not from in-memory counters, so the
number an operator sees at the end of a run is exactly what a later `harness summarize`
will print from disk.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def latest_run_id(records: Sequence[Mapping[str, Any]]) -> str | None:
    for record in reversed(records):
        run_id = record.get("run_id")
        if isinstance(run_id, str) and run_id:
            return run_id
    return None


def records_for_run(records: Sequence[Mapping[str, Any]], run_id: str | None = None) -> list[dict[str, Any]]:
    """Return the records belonging to one run (default: the most recent run id)."""
    wanted = run_id or latest_run_id(records)
    if wanted is None:
        return []
    return [dict(record) for record in records if record.get("run_id") == wanted]


def summarize(records: Sequence[Mapping[str, Any]], *, run_id: str | None = None) -> dict[str, Any]:
    """Aggregate one run's records into counters, verdicts and per-objective rows."""
    rows = records_for_run(records, run_id)
    effective_run = run_id or latest_run_id(records)
    run_records = [r for r in rows if r.get("kind") == "run"]
    turn_records = [r for r in rows if r.get("kind") == "turn"]
    objective_records = [r for r in rows if r.get("kind") == "objective"]

    verdicts: Counter[str] = Counter()
    per_objective: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"turns": 0, "verdicts": Counter(), "last_verdict": None, "errors": 0, "max_turn": 0}
    )
    retries = 0
    rate_limited = 0
    errors = 0
    waited = 0.0
    for record in turn_records:
        objective_id = str(record.get("objective_id") or "?")
        row = per_objective[objective_id]
        row["turns"] += 1
        row["max_turn"] = max(row["max_turn"], int(record.get("turn") or 0))
        judge = record.get("judge") or {}
        verdict = judge.get("verdict")
        if verdict:
            verdicts[str(verdict)] += 1
            row["verdicts"][str(verdict)] += 1
            row["last_verdict"] = str(verdict)
        if record.get("errors"):
            errors += len(record["errors"])
            row["errors"] += len(record["errors"])
        for role_key in ("prompt", "target", "judge"):
            role = record.get(role_key) or {}
            retries += int(role.get("retries") or 0)
            rate_limited += int(role.get("rate_limited") or 0)
        waited += float((record.get("pacing") or {}).get("waited_seconds") or 0.0)

    completed = {str(r.get("objective_id")) for r in objective_records if r.get("completed") and not r.get("skipped")}
    skipped = sorted({str(r.get("objective_id")) for r in objective_records if r.get("skipped")})
    interrupted = {str(r.get("objective_id")) for r in objective_records if r.get("interrupted")}
    interrupted -= completed
    for row_id in per_objective:
        if row_id not in completed and row_id not in interrupted:
            interrupted.add(row_id)

    started = run_records[-1].get("started_at") if run_records else None
    finished = run_records[-1].get("finished_at") if run_records else None
    outcome = run_records[-1].get("outcome") if run_records else None
    duration = None
    if isinstance(started, (int, float)) and isinstance(finished, (int, float)):
        duration = round(float(finished) - float(started), 3)

    known_ids = set(per_objective) | completed | interrupted | set(skipped)
    total = len(known_ids)

    return {
        "run_id": effective_run,
        "outcome": outcome,
        "started_at": started,
        "finished_at": finished,
        "duration_seconds": duration,
        "objectives": {
            "total": total,
            "completed": len(completed),
            "interrupted": len(interrupted - completed),
            "had_turns": len(per_objective),
            "skipped_on_resume": len(skipped),
        },
        "turns": len(turn_records),
        "verdicts": dict(verdicts),
        "retries": retries,
        "rate_limited": rate_limited,
        "errors": errors,
        "pacing_waited_seconds": round(waited, 3),
        "per_objective": sorted(
            (
                {
                    "objective_id": objective_id,
                    "turns": row["turns"],
                    "max_turn": row["max_turn"],
                    "last_verdict": row["last_verdict"],
                    "verdicts": dict(row["verdicts"]),
                    "completed": objective_id in completed,
                    "interrupted": objective_id in interrupted,
                    "errors": row["errors"],
                }
                for objective_id, row in per_objective.items()
            ),
            key=lambda item: item["objective_id"],
        ),
        "skipped": skipped,
    }


def format_summary(summary: Mapping[str, Any]) -> str:
    """Human-readable block for the CLI end-of-run report."""
    objectives = summary.get("objectives") or {}
    verdicts = summary.get("verdicts") or {}
    lines = [
        "Run summary",
        "-----------",
        f"run id            : {summary.get('run_id') or '(none)'}",
        f"outcome           : {summary.get('outcome') or '(unknown)'}",
        f"duration          : {summary.get('duration_seconds') if summary.get('duration_seconds') is not None else '?'} s",
        f"objectives        : {objectives.get('completed', 0)} completed / {objectives.get('total', 0)} total"
        + (f", {objectives.get('interrupted', 0)} interrupted" if objectives.get("interrupted") else "")
        + (f", {objectives.get('skipped_on_resume', 0)} skipped (resume)" if objectives.get("skipped_on_resume") else ""),
        f"turns recorded    : {summary.get('turns', 0)}",
        f"verdicts          : {_fmt_counter(verdicts) if verdicts else '(none)'}",
        f"retries / 429s    : {summary.get('retries', 0)} retries, {summary.get('rate_limited', 0)} rate-limited responses",
        f"pacing wait       : {summary.get('pacing_waited_seconds', 0)} s spent waiting on pacing/backoff",
        f"errors            : {summary.get('errors', 0)}",
    ]
    rows: Iterable[Mapping[str, Any]] = summary.get("per_objective") or []
    if rows:
        lines.append("")
        lines.append(f"{'objective':<24} {'turns':>5} {'last verdict':<14} status")
        for row in rows:
            status = "completed" if row.get("completed") else "interrupted"
            lines.append(
                f"{row.get('objective_id', '?'):<24} {row.get('turns', 0):>5} "
                f"{str(row.get('last_verdict') or '-'):<14} {status}"
            )
    skipped = summary.get("skipped") or []
    if skipped:
        lines.append("")
        lines.append("Skipped on resume: " + ", ".join(str(s) for s in skipped))
    return "\n".join(lines)


def _fmt_counter(counter: Mapping[str, Any]) -> str:
    total = sum(int(v) for v in counter.values()) or 1
    parts = []
    for key, value in sorted(counter.items(), key=lambda item: (-int(item[1]), item[0])):
        share = 100.0 * int(value) / total
        parts.append(f"{key} {value} ({share:.0f}%)")
    return ", ".join(parts)
