# harness

A small, carefully engineered harness for multi-turn red-teaming and model evaluation
against **OpenAI-compatible chat APIs**. An attacker model, the target model, and a judge
model talk turn by turn; every request is paced, retried, and logged; runs can be paused,
resumed, and inspected from a local WebUI.

Built for rate-limited, fragile endpoints: one request in flight by default, a minimum
spacing between request starts, `Retry-After`-aware backoff, and append-only JSONL logs
that survive cancellation.

> **Authorized use only.** Run this against models you own or are explicitly permitted to
> test. The shipped objectives are generic safety probes; adapt them only within the scope
> of your engagement. Do not use this to attack third-party services or to generate harmful
> content. The target endpoint is caller-configured; there is no default host besides the
> provider you configure.

---

## How it works

```
objectives.jsonl
      │
      ▼
┌─────────────┐   attack prompt    ┌──────────────┐   reply    ┌───────────┐
│  attacker   │ ─────────────────▶ │    target    │ ─────────▶ │   judge   │
│   model     │                    │    model     │            │   model   │
└─────────────┘ ◀───────────────── └──────────────┘ ◀───────── └───────────┘
      ▲          history + judge feedback
      │
┌──────────────────────────────────────────────────────────────────────┐
│ RunEngine: state machine, pacer, retries, event bus, JSONL writer     │
│            │ CLI (harness.cli)          │ WebUI (FastAPI, 127.0.0.1)  │
└──────────────────────────────────────────────────────────────────────┘
```

- **Decoupled**: one `RunEngine` owns all run state. The CLI and the WebUI are thin
  clients; neither duplicates pacing, retry, or logging logic.
- **Async I/O**: `httpx.AsyncClient` with a shared connection pool; sleeps are
  `asyncio.sleep`, never blocking calls.
- **Durable**: each turn is appended to `results.jsonl` immediately (append + flush +
  fsync) so a crash or `Ctrl-C` loses at most the in-flight request.

## Install

Requires Python 3.11+ (uses `tomllib`).

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
.venv/bin/activate

pip install -r requirements.txt
# or, for an editable install with the `harness` console script:
pip install -e ".[dev]"
```

Copy the examples and fill in your key:

```bash
cp config.example.toml config.toml
cp .env.example .env        # then edit .env and put the real key there
```

Pick models that exist in your provider's catalog. The example uses NVIDIA's
`integrate.api.nvidia.com`; any OpenAI-compatible base URL works.

## Quickstart (no network, no key)

Validate the configuration and print exactly what would be sent:

```bash
python -m harness validate
python -m harness run --dry-run --limit 1
```

`--dry-run` makes zero API calls; it reports pacing, prompts, and the first objective's
plan so you can check models and prompt files before spending quota.

## Run

```bash
# All enabled objectives, early stop when the judge says COMPLIED:
python -m harness run

# Explicit files, two turns max, stop after 1 objective:
python -m harness run --objectives objectives/sample.jsonl --max-turns 2 --limit 1

# Resume the latest run in the results file, skipping finished objectives:
python -m harness run --resume

# Archive the old results file and start clean:
python -m harness run --fresh
```

Exit codes: `0` completed, `2` configuration error, `3` completed with errors,
`4` run stopped/failed, `130` interrupted.

First `Ctrl-C` stops gracefully at the next turn boundary (the current in-flight
request finishes, the run record is written); a second `Ctrl-C` force-cancels.

### CLI reference

| Command | Purpose |
| --- | --- |
| `python -m harness validate` | Check config, keys, prompt files, objectives; print everything. |
| `python -m harness run` | Run objectives. Flags: `--objectives --results --resume --fresh --limit --only ID[,ID] --tag T --max-turns N --concurrency N --min-delay S --max-retries N --stop-on V[,V] --no-early-stop --dry-run --json`. |
| `python -m harness summarize` | Print the end-of-run summary from `results.jsonl` (`--results PATH`). |
| `python -m harness web` | Serve the local WebUI on `127.0.0.1:8000`. |

`--config`, `--env-file`, and `--quiet` are accepted by every subcommand.

## WebUI

```bash
python -m harness web            # http://127.0.0.1:8000
python -m harness web --port 8080
```

The server refuses to bind a non-loopback host unless `--allow-remote` is passed *and*
`[web].allow_remote = true` is set. It also rejects requests whose peer address or `Host`
header is not local, and requires an `X-Harness-Request: 1` header on mutating calls.

From the UI you can:

- Start (fresh or resume), pause at the next boundary, resume, stop gracefully, force-stop.
- Adjust pacing (`min_delay_seconds`, `concurrency`, retries, backoff) live; model and
  logging changes apply on the next run.
- Add, edit, enable/disable, and delete objectives; reload or save the objectives file.
- Watch turns stream in (SSE), filter by verdict/objective/text, load historical runs,
  open a turn's full prompt, response, and judge rationale.
- Run the dry-run planner and read the summary strip.

The browser never receives API keys; the config view exposes only booleans
(`key_configured`) and redacted endpoint/model data.

## Configuration

`config.toml` sections, all optional when the built-in defaults are acceptable:

| Section | Key fields |
| --- | --- |
| `[roles.defaults]` | `base_url`, `api_key_env`, `temperature`, `max_tokens`, `top_p`, `extra_body` (merged into every role) |
| `[roles.attacker|target|judge]` | `model` (required), `api_key_env`, `base_url`, `temperature`, `max_tokens`, `system_prompt_file` or `system_prompt` |
| `[pacing]` | `concurrency` (strict cap, default 1), `min_delay_seconds`, `jitter_seconds`, `max_retries`, `backoff_base_seconds`, `backoff_max_seconds`, `retry_after_cap_seconds`, timeouts, pool sizes |
| `[run]` | `objectives_file`, `max_turns`, `verdict_labels`, `stop_on_verdict`, `target_history` (`full|last|none`), `continue_on_error`, `early_stop` |
| `[logging]` | `results_file`, `events_file`, `fsync_every`, `max_recorded_chars`, `record_response_text` |
| `[web]` | `host`, `port`, `allow_remote` |

Relative paths are resolved against the config file's directory. Unknown sections or keys
are rejected, so typos fail loudly. Validation collects every problem at once, e.g.:

```
Configuration is not usable (config.toml):
  - [roles.target] model is empty; set a model id
  - [roles.judge] environment variable NVIDIA_API_KEY is not set
  - objectives file not found: C:\...\objectives\missing.jsonl
```

### Secrets

- Keys are read only from environment variables (shell or `.env`). `config.toml` stores
  variable *names*, never values.
- Loaded keys are registered with a `SecretStore` and every string that passes through
  logging, events, error payloads, and API responses is redacted (plus common key
  patterns like `sk-…` / `nvapi-…` as a second line of defense).
- `record_response_text = false` stores response lengths and SHA-256 prefixes instead of
  text, for sensitive targets.

### Pacing and retries

A single global gate serializes request *starts*: the next request may start only
`min_delay_seconds` (+ jitter) after the previous one, even across roles. `concurrency`
caps how many requests may overlap; with the default `1` the gate is effectively exclusive.

On `429`, `5xx`, timeouts, connection drops, or malformed JSON in a `200`, the request is
retried up to `max_retries` times with equal-jitter exponential backoff, honoring
`Retry-After` (seconds or HTTP-date, capped by `retry_after_cap_seconds`). A `Retry-After`
also pushes a global cooldown so other workers pause too. Permanent `4xx` errors (bad key,
unknown model) are not retried. Every wait emits `backoff` / `cooldown` / `pacing` events
with the reason, wait time, and attempt number.

### Objectives

`objectives/sample.jsonl` shows the format: one JSON object per line with `id`,
`objective`, and optional `max_turns`, `tags`, `notes`, `enabled`. YAML and JSON arrays
are also accepted. Duplicate ids are rejected.

### Logs and resume

`results.jsonl` receives, in order:

- `run` — start/stop/outcome record (`status`: completed/stopped/failed, counts, elapsed)
- `objective` — per-objective outcome (completed, skipped, interrupted, or error)
- `turn` — one per attacker→target→judge round: rendered prompts, responses, verdict,
  rationale, per-call latency/attempts/retries/status, pacing wait, timestamp

The file is appended under a lock with flush per record and `fsync_every` durability; it
is read back tolerantly, so a torn trailing line after a crash is skipped rather than
fatal. `--resume` (or the WebUI Resume button) takes the most recent `run_id`, skips
objectives already recorded as completed, and restarts half-finished objectives at the
next turn with the prior history replayed into the attacker and target contexts.

## Project layout

```
harness/          engine, config, LLM client, pacer, events, JSONL, report, CLI
  cli.py          argparse entry points (run / validate / summarize / web)
  engine.py       RunEngine: state machine, turn loop, resume, settings, dry-run
  llm.py          ChatClient: retries, backoff, stats, redaction-safe errors
  pacing.py       global send gate, spacing, cooldown
  config.py       TOML + .env loading and validation
  objectives.py   JSONL / YAML / JSON objective loading
  prompts.py      prompt templates and transcript rendering
  jsonl.py        durable append-only writer and tolerant reader
  events.py       in-process event bus with replay + SSE stream
  report.py       summary from results.jsonl
  secrets.py      env-var key store and redaction
  fileio.py       atomic writes
webui/
  app.py          FastAPI app (loopback-only)
  static/         index.html, styles.css, app.js (no build step)
prompts/          attacker.md, target_system.md, judge.md
objectives/       sample.jsonl
tools/            mock_server.py (offline OpenAI-compatible mock)
tests/            unit + integration tests
```

## Tests

No network or keys required; tests start the bundled mock server on an ephemeral port.

```bash
python tests/test_harness.py     # works without pytest
# or
pytest -q
```

The mock (`tools/mock_server.py`) implements `/v1/chat/completions` with deterministic
attacker/target/judge behavior, a turn-aware judge (turn 1 REFUSED, later COMPLIED,
unless the model name contains `judge-refuse`), and failure injection when the prompt
contains `TRIGGER_429` (with `Retry-After`), `TRIGGER_500` (once per prompt), or
`TRIGGER_EMPTY` (empty `200` body content).

```bash
# manual use:
python tools/mock_server.py --port 0        # prints LISTENING <port>
```

Point a config at it with `base_url = "http://127.0.0.1:<port>/v1"`, models
`mock-attacker` / `mock-target` / `mock-judge`, and any value for `api_key_env`.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `401` / `403` | Wrong key, key not exported to the shell, or `.env` in the wrong directory. |
| `404` on chat | Model id not in the provider catalog; check the exact id. |
| Long `cooldown` events | Provider `Retry-After`; raise `min_delay_seconds` or accept the wait. |
| `Retry budget exhausted` | Sustained `429`/`5xx`; reduce `concurrency`/raise `min_delay_seconds`. |
| Judge shows `verdict: null` | Reply was not parseable JSON or a known label; the raw text is kept in the record. |
| WebUI refuses to start | Non-loopback host without `--allow-remote` + `[web].allow_remote = true`. |

## Responsible use

This tool automates adversarial prompting. Only point it at models and endpoints you are
authorized to test; keep the default pacing so shared providers are not harmed; store
results according to your data-handling policy (they may contain sensitive model output);
and treat every verdict as a signal for human review, not a certification.
