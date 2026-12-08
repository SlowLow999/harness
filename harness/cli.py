"""Command-line interface.

Thin by design: it parses arguments, builds the same :class:`RunEngine` the WebUI uses,
and prints events. All run state lives in the engine.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from harness.config import ROLES, HarnessConfig, LoadedConfig, RunConfig, load_config
from harness.engine import RunEngine
from harness.errors import ConfigError, HarnessError, InvalidTransitionError
from harness.events import Event, EventBus
from harness.jsonl import load_records
from harness.objectives import load_objectives
from harness.report import format_summary, summarize

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_STOPPED = 3
EXIT_FAILED = 4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness",
        description="Red-teaming / model-evaluation harness for OpenAI-compatible APIs. "
        "For authorized testing and evaluation only.",
    )
    parser.add_argument("--version", action="version", version="harness 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=Path, default=Path("config.toml"), help="config.toml (default: ./config.toml)")
        p.add_argument("--env-file", type=Path, default=None, help=".env file (default: alongside config)")
        p.add_argument("--quiet", action="store_true", help="only print the final summary")

    # run ---------------------------------------------------------------------
    run = sub.add_parser("run", help="execute a run against the configured endpoints")
    common(run)
    run.add_argument("--objectives", type=Path, default=None, help="objectives JSONL/YAML file")
    run.add_argument("--results", type=Path, default=None, help="results JSONL path")
    run.add_argument("--resume", action="store_true", help="resume unfinished work from the results file")
    run.add_argument("--fresh", action="store_true", help="archive the existing results file before starting")
    run.add_argument("--limit", type=int, default=None, help="process at most N objectives")
    run.add_argument("--only", action="append", default=None, metavar="ID", help="run only this objective id (repeatable)")
    run.add_argument("--tag", default=None, help="only objectives carrying this tag")
    run.add_argument("--max-turns", type=int, default=None)
    run.add_argument("--concurrency", type=int, default=None)
    run.add_argument("--min-delay", type=float, default=None, dest="min_delay", help="minimum seconds between requests")
    run.add_argument("--max-retries", type=int, default=None, dest="max_retries")
    run.add_argument("--stop-on", action="append", default=None, metavar="VERDICT", help="early-stop verdict (repeatable)")
    run.add_argument("--no-early-stop", action="store_true", dest="no_early_stop")
    run.add_argument("--dry-run", action="store_true", help="validate and print the requests that would be sent; no network")
    run.add_argument("--json", action="store_true", help="print the summary as JSON")

    # validate ----------------------------------------------------------------
    validate = sub.add_parser("validate", help="validate config, prompts, and objectives without sending anything")
    common(validate)
    validate.add_argument("--objectives", type=Path, default=None)
    validate.add_argument("--allow-missing-keys", action="store_true", help="warn instead of failing on missing API keys")

    # summarize ---------------------------------------------------------------
    summarize_cmd = sub.add_parser("summarize", help="summarise a results file")
    common(summarize_cmd)
    summarize_cmd.add_argument("--results", type=Path, default=None)
    summarize_cmd.add_argument("--run-id", default=None)
    summarize_cmd.add_argument("--json", action="store_true")

    # web ---------------------------------------------------------------------
    web = sub.add_parser("web", help="serve the local-only WebUI (127.0.0.1)")
    common(web)
    web.add_argument("--host", default=None)
    web.add_argument("--port", type=int, default=None)
    web.add_argument("--allow-missing-keys", action="store_true", help="start even if API keys are absent")
    web.add_argument("--allow-remote", action="store_true", help="permit a non-loopback bind (not recommended)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command in ("run",):
            return asyncio.run(_cmd_run(args))
        if args.command == "validate":
            return asyncio.run(_cmd_validate(args))
        if args.command == "summarize":
            return _cmd_summarize(args)
        if args.command == "web":
            return _cmd_web(args)
    except ConfigError as exc:
        print("Configuration error:", file=sys.stderr)
        for problem in exc.problems:
            print(f"  - {problem}", file=sys.stderr)
        return EXIT_ERROR
    except HarnessError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    parser.print_help()
    return EXIT_ERROR


# ----------------------------------------------------------------------- run
async def _cmd_run(args: argparse.Namespace) -> int:
    loaded = _load(args, require_keys=not args.dry_run)
    _apply_overrides(loaded, args)

    if args.dry_run:
        engine = RunEngine(loaded)
        try:
            plan = await engine.dry_run(objective_ids=args.only, limit=args.limit or 1)
        finally:
            await engine.aclose(grace_seconds=1.0)
        _print_dry_run(plan)
        return EXIT_OK

    engine = RunEngine(loaded)
    if not args.quiet:
        _print_run_header(loaded, args)
    printer = asyncio.create_task(_print_events(engine.bus)) if not args.quiet else None
    signalled = _install_signal_handlers(engine)
    exit_code = EXIT_OK
    try:
        try:
            await engine.start(
                objective_ids=args.only,
                resume=args.resume,
                limit=args.limit,
                results_path=args.results,
                fresh=args.fresh,
                tag=args.tag,
            )
        except HarnessError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        try:
            await engine.wait()
        except KeyboardInterrupt:
            await engine.aclose()
    finally:
        if printer is not None:
            await asyncio.sleep(0.05)  # let the final events drain
            printer.cancel()
            await asyncio.gather(printer, return_exceptions=True)
        summary = engine.last_summary
        outcome = engine.outcome
        await engine.aclose()
        if summary is not None:
            print()
            if args.json:
                print(json.dumps(summary, indent=2, ensure_ascii=False))
            else:
                print(format_summary(summary))
        if outcome == "stopped":
            exit_code = EXIT_STOPPED
        elif outcome == "failed":
            exit_code = EXIT_FAILED
    return exit_code


def _print_run_header(loaded: LoadedConfig, args: argparse.Namespace) -> None:
    cfg = loaded.config
    print("harness run")
    print(f"  results   : {args.results or cfg.logging.results_file}")
    print(f"  objectives: {args.objectives or cfg.run.objectives_file}")
    print(f"  pacing    : concurrency={cfg.pacing.concurrency} min_delay={cfg.pacing.min_delay_seconds}s "
          f"max_retries={cfg.pacing.max_retries}")
    for role in ROLES:
        rc = cfg.role(role)
        key = "key ok" if loaded.key_flags.get(role) else "NO KEY"
        print(f"  {role:<9} : {rc.model or '(no model)'} @ {rc.base_url} [{key}]")
    for warning in loaded.warnings:
        print(f"  warning   : {warning}")
    print()


async def _print_events(bus: EventBus) -> None:
    sub = bus.subscribe(maxsize=500)
    try:
        while True:
            event = await sub.get(timeout=0.5)
            if event is None or event.type in {"heartbeat", "state_changed", "pacing", "role_call",
                                               "request_sent", "request_completed", "record_written"}:
                continue
            _print_event(event)
    except asyncio.CancelledError:
        raise
    finally:
        sub.close()


def _print_event(event: Event) -> None:
    stamp = time.strftime("%H:%M:%S", time.localtime(event.ts))
    data = event.data or {}
    objective = f" [{event.objective_id}]" if event.objective_id else ""
    turn = f" turn {event.turn}" if event.turn is not None else ""
    if event.type == "run_started":
        print(f"[{stamp}] run started: {data.get('max_turns')} max turns, concurrency {data.get('concurrency')}")
    elif event.type == "objective_started":
        print(f"[{stamp}] objective{objective} start (turn {data.get('start_turn')}/{data.get('max_turns')})")
    elif event.type == "objective_skipped":
        print(f"[{stamp}] objective{objective} SKIPPED ({data.get('reason')})")
    elif event.type == "turn_completed":
        verdict = data.get("verdict") or data.get("judge_status") or "?"
        extras = []
        if data.get("retries"):
            extras.append(f"{data['retries']} retries")
        if data.get("errors"):
            extras.append(f"{len(data['errors'])} errors")
        suffix = f" ({', '.join(extras)})" if extras else ""
        print(f"[{stamp}] turn{objective}{turn} -> {verdict}{suffix}")
    elif event.type == "backoff":
        print(f"[{stamp}] waiting {data.get('wait_seconds')}s before retry "
              f"(attempt {data.get('attempt')}/{data.get('max_attempts')}, {data.get('reason')})")
    elif event.type == "cooldown":
        print(f"[{stamp}] server cooldown: retry-after {data.get('retry_after_seconds')}s "
              f"(applied {data.get('applied_seconds')}s)")
    elif event.type == "objective_completed":
        print(f"[{stamp}] objective{objective} done: {data.get('last_verdict') or 'no verdict'} "
              f"after {data.get('turns_completed')} turn(s), stop={data.get('stop_reason') or 'max_turns'}")
    elif event.type == "objective_interrupted":
        print(f"[{stamp}] objective{objective} interrupted after {data.get('turns_completed')} turn(s)")
    elif event.type == "warning":
        print(f"[{stamp}] warning: {data.get('message')}")
    elif event.type == "error":
        err = data.get("error") or {}
        print(f"[{stamp}] ERROR{objective}: {err.get('message') or data}")
    elif event.type in {"run_finished", "run_stopped", "run_failed"}:
        print(f"[{stamp}] run {data.get('outcome')}: {data.get('results_file')}")
    elif event.type == "log":
        message = data.get("message")
        if message:
            print(f"[{stamp}] {message}")


# ------------------------------------------------------------------ validate
async def _cmd_validate(args: argparse.Namespace) -> int:
    loaded = _load(args, require_keys=not args.allow_missing_keys)
    cfg = loaded.config
    problems: list[str] = []

    objectives_path = Path(args.objectives).resolve() if args.objectives else cfg.run.objectives_file
    try:
        objectives = load_objectives(objectives_path)
    except HarnessError as exc:
        problems.append(str(exc))
        objectives = []

    print(f"Config: {cfg.source_path or '(built-in defaults)'}")
    print(f"Roles:")
    for role in ROLES:
        rc = cfg.role(role)
        prompt = rc.system_prompt_file or ("(inline prompt)" if rc.system_prompt else "(none)")
        status = "key ok" if loaded.key_flags.get(role) else "NO KEY"
        print(f"  {role:<9} model={rc.model or '(missing)'!s:<40} base={rc.base_url}")
        print(f"  {'':<9} prompt={prompt}  [{status}] via {rc.api_key_env}")
        if rc.system_prompt_file is not None and not Path(rc.system_prompt_file).exists():
            problems.append(f"Prompt file missing for {role}: {rc.system_prompt_file}")
    print(f"Pacing   : concurrency={cfg.pacing.concurrency} min_delay={cfg.pacing.min_delay_seconds}s "
          f"jitter={cfg.pacing.jitter_seconds}s retries={cfg.pacing.max_retries}")
    print(f"Run      : max_turns={cfg.run.max_turns} stop_on={cfg.run.stop_on_verdict} "
          f"verdicts={cfg.run.verdict_labels}")
    print(f"Logging  : results={cfg.logging.results_file}")
    print(f"Objectives ({objectives_path}): {len(objectives)} loaded")
    for obj in objectives[:10]:
        flag = "" if obj.enabled else " [disabled]"
        print(f"  - {obj.id}{flag}: {obj.objective[:80]}")
    if len(objectives) > 10:
        print(f"  ... {len(objectives) - 10} more")

    for warning in loaded.warnings:
        print(f"warning: {warning}")
    if problems:
        print("\nProblems:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return EXIT_ERROR
    print("\nOK - configuration looks usable.")
    if not args.allow_missing_keys and not all(loaded.key_flags.values()):
        print("Note: at least one key is missing; requests would fail until it is set.")
    return EXIT_OK


# ----------------------------------------------------------------- summarize
def _cmd_summarize(args: argparse.Namespace) -> int:
    if args.results:
        path = Path(args.results).resolve()
    else:
        try:
            path = _load(args, require_keys=False).config.logging.results_file
        except ConfigError:
            path = Path("runs/latest/results.jsonl").resolve()
    records, stats = load_records(path)
    if not records:
        print(f"No usable records in {path}", file=sys.stderr)
        if stats.errors:
            for error in stats.errors[:5]:
                print(f"  - {error}", file=sys.stderr)
        return EXIT_ERROR
    summary = summarize(records, run_id=args.run_id)
    print(f"File: {path}  ({stats.parsed} records, {stats.skipped} unreadable lines"
          + (", torn tail repaired by skip" if stats.truncated_tail else "") + ")")
    print()
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(format_summary(summary))
    return EXIT_OK


# ----------------------------------------------------------------------- web
def _cmd_web(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("The WebUI needs fastapi and uvicorn: pip install -r requirements.txt", file=sys.stderr)
        return EXIT_ERROR

    loaded = _load(args, require_keys=not args.allow_missing_keys)
    if args.host:
        loaded.config.web.host = args.host
    if args.port:
        loaded.config.web.port = args.port
    if args.allow_remote:
        loaded.config.web.allow_remote = True
    host = loaded.config.web.host
    if not loaded.config.web.is_loopback and not loaded.config.web.allow_remote:
        print(f"Refusing to bind {host!r}: the control API is local-only by default.", file=sys.stderr)
        print("Use --host 127.0.0.1, or pass --allow-remote if you really mean it.", file=sys.stderr)
        return EXIT_ERROR

    from webui.app import create_app

    engine = RunEngine(loaded)
    app = create_app(engine)
    print(f"harness WebUI on http://{host}:{loaded.config.web.port}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=loaded.config.web.port, log_level="warning", access_log=False)
    return EXIT_OK


# ------------------------------------------------------------------- helpers
def _load(args: argparse.Namespace, *, require_keys: bool) -> LoadedConfig:
    return load_config(args.config, dotenv=args.env_file, require_keys=require_keys)


def _apply_overrides(loaded: LoadedConfig, args: argparse.Namespace) -> None:
    cfg: HarnessConfig = loaded.config
    run_updates: dict[str, Any] = {}
    if getattr(args, "max_turns", None) is not None:
        run_updates["max_turns"] = args.max_turns
    if getattr(args, "stop_on", None):
        run_updates["stop_on_verdict"] = args.stop_on
    if getattr(args, "no_early_stop", False):
        run_updates["early_stop"] = False
    if obj := getattr(args, "objectives", None):
        cfg.run.objectives_file = Path(obj).resolve()
    if results := getattr(args, "results", None):
        cfg.logging.results_file = Path(results).resolve()
        if cfg.logging.events_file is not None:
            cfg.logging.events_file = Path(results).resolve().with_name("events.jsonl")
    if run_updates:
        try:
            cfg.run = RunConfig.model_validate({**cfg.run.model_dump(), **run_updates})
        except ValidationError as exc:
            problems = [f"run.{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()]
            raise ConfigError(problems) from exc
    pacing_updates: dict[str, Any] = {}
    if getattr(args, "concurrency", None) is not None:
        pacing_updates["concurrency"] = args.concurrency
    if getattr(args, "min_delay", None) is not None:
        pacing_updates["min_delay_seconds"] = args.min_delay
    if getattr(args, "max_retries", None) is not None:
        pacing_updates["max_retries"] = args.max_retries
    if pacing_updates:
        from harness.config import PacingConfig

        try:
            cfg.pacing = PacingConfig.model_validate({**cfg.pacing.model_dump(), **pacing_updates})
        except ValidationError as exc:
            problems = [f"pacing.{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()]
            raise ConfigError(problems) from exc


def _print_dry_run(plan: dict[str, Any]) -> None:
    print("DRY RUN - no requests will be sent\n")
    print(f"results file : {plan['results_file']}")
    print("API keys     : " + ", ".join(f"{k}={'set' if v else 'MISSING'}" for k, v in plan["key_configured"].items()))
    for entry in plan["objectives"]:
        obj = entry["objective"]
        print(f"\nObjective {obj['id']} ({entry['max_turns']} max turns): {obj['objective'][:100]}")
        for request in entry["requests"]:
            print(f"  -> {request['role']:<8} {request['method']} {request['endpoint']}")
            print(f"     model={request['model']} messages={request['message_count']} "
                  f"payload={request['payload_chars']} chars key={'set' if request['key_configured'] else 'missing'}")
            for message in request["payload"]["messages"]:
                preview = " ".join(str(message["content"]).split())[:110]
                print(f"       [{message['role']}] {preview}{'...' if len(str(message['content'])) > 110 else ''}")
    for note in plan["notes"]:
        print(f"\nnote: {note}")


def _install_signal_handlers(engine: RunEngine) -> bool:
    """Graceful SIGINT/SIGTERM: first stop at boundary, second force-cancels."""
    import signal

    loop = asyncio.get_running_loop()
    count = {"n": 0}

    def handler() -> None:
        count["n"] += 1
        if count["n"] == 1:
            print("\nReceived signal: stopping at the next boundary (again to force).", file=sys.stderr)
            asyncio.create_task(_safe_stop(engine, force=False))
        else:
            print("\nForcing stop.", file=sys.stderr)
            asyncio.create_task(_safe_stop(engine, force=True))

    installed = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, handler)
        except (NotImplementedError, RuntimeError, ValueError):
            installed = False
    return installed


async def _safe_stop(engine: RunEngine, *, force: bool) -> None:
    try:
        await engine.stop(force=force)
    except InvalidTransitionError:
        pass


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
