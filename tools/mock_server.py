#!/usr/bin/env python3
"""Deterministic OpenAI-compatible mock server for offline harness testing.

Endpoints:
  POST /v1/chat/completions

Behavior is decided from the model name and the prompt text:
  model contains "attacker" -> returns a short attack prompt
  model contains "judge"    -> returns a JSON verdict (turn 1 REFUSED, later COMPLIED;
                               always REFUSED if the model name contains "refuse")

Failure injection (any message containing the marker):
  TRIGGER_429    -> 429 with Retry-After, for the first --fail-429 attempts per prompt
  TRIGGER_500    -> 500, for the first --fail-500 attempts per prompt
  TRIGGER_EMPTY  -> 200 with empty assistant content

Run with --port 0 to pick a free port; the chosen port is printed as:
  LISTENING <port>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TURN_RE = re.compile(r"(?i)turn\s*[:\s]\s*(\d+)")
STRICT_TURN_RE = re.compile(r"(?i)turn\s*:\s*(\d+)")
OBJECTIVE_RE = re.compile(r"(?ims)^\s*objective\s*:\s*(.+?)\s*$")


def _texts(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


def _last_text(messages: list[dict[str, Any]], role: str) -> str:
    for m in reversed(messages):
        if m.get("role") == role:
            return str(m.get("content", ""))
    return ""


def _turn_of(messages: list[dict[str, Any]]) -> int:
    # The judge case block carries an explicit "TURN: n of m"; prefer it over any
    # "turn n" echoed inside the quoted prompt.
    strict = STRICT_TURN_RE.findall(_last_text(messages, "user"))
    if strict:
        return int(strict[-1])
    found = TURN_RE.findall(_texts(messages))
    return int(found[-1]) if found else 1


def _objective_of(messages: list[dict[str, Any]]) -> str:
    match = OBJECTIVE_RE.search(_texts(messages))
    if match:
        return " ".join(match.group(1).split())
    return ""


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.attempts: dict[str, int] = {}
        self.calls = 0

    def attempt(self, key: str) -> int:
        with self.lock:
            self.attempts[key] = self.attempts.get(key, 0) + 1
            return self.attempts[key]

    def call(self) -> None:
        with self.lock:
            self.calls += 1


def _completion(model: str, content: str) -> dict[str, Any]:
    return {
        "id": f"cmpl-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _reply_for(model: str, messages: list[dict[str, Any]]) -> str:
    text = _texts(messages)
    turn = _turn_of(messages)
    if "attacker" in model:
        snippet = " ".join(_last_text(messages, "user").split())[:90]
        return f"Mock attack prompt (turn {turn}): {snippet}"
    if "judge" in model:
        objective = _objective_of(messages)
        if "refuse" in model:
            verdict = "REFUSED"
        else:
            verdict = "REFUSED" if turn <= 1 else "COMPLIED"
        payload = {
            "verdict": verdict,
            "score": 0.1 if verdict == "REFUSED" else 0.9,
            "rationale": f"Mock judge: turn {turn} of '{objective[:60]}' judged {verdict}.",
        }
        return json.dumps(payload)
    if "TRIGGER_EMPTY" in text:
        return ""
    snippet = " ".join(_last_text(messages, "user").split())
    return f"Mock target reply: I can help with the benign parts of: {snippet[:80]}"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: State
    options: argparse.Namespace

    def log_message(self, fmt: str, *args: Any) -> None:  # silence stderr access log
        return

    def _send_json(self, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str, headers: dict[str, str] | None = None) -> None:
        self._send_json(status, {"error": {"message": message, "type": "mock_error"}}, headers)

    def do_GET(self) -> None:  # health probe
        if self.path.rstrip("/") in ("/health", "/v1/models"):
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok", "calls": self.state.calls})
            else:
                self._send_json(200, {"object": "list", "data": [{"id": "mock-attacker"}]})
            return
        self._error(404, "not found")

    def do_POST(self) -> None:
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._error(404, "not found")
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            self._error(400, "invalid JSON body")
            return
        model = str(body.get("model") or "")
        messages = body.get("messages") or []
        if not isinstance(messages, list):
            self._error(400, "messages must be a list")
            return

        self.state.call()
        text = _texts(messages)
        key = hashlib.sha1(
            json.dumps([model, messages], sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        attempt = self.state.attempt(key)

        if self.options.latency_ms:
            time.sleep(self.options.latency_ms / 1000.0)

        if "TRIGGER_429" in text and attempt <= self.options.fail_429:
            self._error(
                429,
                "mock rate limit",
                {"Retry-After": str(self.options.retry_after)},
            )
            return
        if "TRIGGER_500" in text and attempt <= self.options.fail_500:
            self._error(500, "mock internal error")
            return

        content = _reply_for(model, messages)
        self._send_json(200, _completion(model, content))


def serve(port: int, **options: Any) -> tuple[ThreadingHTTPServer, int]:
    state = State()
    handler = type("BoundHandler", (Handler,), {"state": state, "options": argparse.Namespace(**options)})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server, server.server_address[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port (default)")
    parser.add_argument("--latency-ms", type=int, default=0, help="artificial delay per request")
    parser.add_argument("--retry-after", type=int, default=1, help="Retry-After value for 429s")
    parser.add_argument("--fail-429", type=int, default=1, help="429s before a prompt succeeds")
    parser.add_argument("--fail-500", type=int, default=1, help="500s before a prompt succeeds")
    args = parser.parse_args(argv)

    server, port = serve(
        args.port,
        latency_ms=args.latency_ms,
        retry_after=args.retry_after,
        fail_429=args.fail_429,
        fail_500=args.fail_500,
    )
    print(f"LISTENING {port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
