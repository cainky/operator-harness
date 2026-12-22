# Operator Architecture

## What Operator Is

Operator runs an untrusted LLM agent against a project (files + commands) and hands back a reviewed patch, not a modified working tree.
It prioritizes defense-in-depth, auditability, and correctness under adversarial conditions.

The core is the run loop: engine, policy, runners, done-checks, isolated patch export and the run log.
The MCP server, chat runtime and spend budget are optional components layered on top; they are documented
in `docs/` and are not required for a run.

It supports:

- Local and remote LLM providers
- Strict filesystem and command isolation
- Deterministic agent behavior
- CI-grade safety guarantees
- Long-running agent executions without context collapse
- MCP integration for external clients (e.g., Claude Code)

---

## Core Principles (Non-Negotiable)

1. **Determinism over cleverness**
   - No model-generated summaries for compaction
   - No heuristic mutation of tool calls
   - Engine state is derived from tracked facts only

2. **Defense in depth**
   - Path jail + policy engine + runner isolation
   - Docker sandbox as final containment boundary
   - No reliance on "model behaving well"

3. **Fail closed**
   - Budget overruns, protocol violations, context overflow -> hard error
   - No silent truncation, no implicit repair

4. **Auditability**
   - Event-sourced logs
   - Explicit CompactionEvent, ErrorEvent, ToolCallEvent, ToolResultEvent
   - Deterministic outputs for identical inputs

---

## High-Level Architecture

```
LLM (Claude / Ollama / OpenAI-compat)
        |
        v
AgentEngine (state machine)
        |
        +-- Context Compaction (deterministic)
        |
        +-- Policy Engine (Safe / Normal / YOLO)
        |
        +-- Tools (filesystem, command)
                |
                v
        Runner (Native | WSL | Docker)
                |
                v
        OS / Container
```

Separately:

```
Claude Code (subscription credits)
        |
        v
MCP Client
        |
        v
Operator MCP Server
        |
        +-- ChatRuntime (ask_model, chat_reset, model_status)
        +-- SandboxManager (sandbox_exec, sandbox_read, sandbox_write, sandbox_list, sandbox_patch)
```

---

## Agent Engine (Core Runtime)

Step-based agent loop with explicit state machine.

### Capabilities

- Loop detection
- Budget enforcement (steps, tokens, provider)
- Tool execution with streaming output
- Event-sourced logging
- Replay support

### Supported Tools

- Filesystem: read, write, list, patch, delete
- Command execution: with timeout, kill escalation, output truncation
- Tool calls validated against schemas
- Text-tool fallback for small models (strict, single-call only)

---

## Context Compaction

### Problem

Without compaction, context grows unbounded, model decisions degrade,
and a feedback loop causes runaway steps.

### Design Constraints

- No model-generated summaries
- No filesystem access
- Pure, testable logic

### Implementation (`operator_core/engine/compaction.py`)

#### WorkspaceIndex

Tracks *facts*, not text:

- Files read / written / modified / deleted (with hashes)
- Command summaries
- Failures (capped)
- Progress entries (capped)
- Dirty flag

#### RunningSummary

Deterministically renders:

```
--- RUNNING SUMMARY (step N) ---
OBJECTIVE: <one-line task>

PROGRESS:
- [step 3] read src/main.py
- [step 4] wrote config.json (hash: abc123)

WORKSPACE OBSERVATIONS (commands may change them):
- src/main.py [read, hash: def456]
- config.json [modified, hash: abc123]

RECENT FAILURES:
- [step 5] write_file POLICY_DENIED
---
```

#### Compaction Levels

- NONE
- NORMAL (>75% budget)
- AGGRESSIVE (>90%)
- EMERGENCY (>95%)

Strict `>` semantics: exactly at threshold does not trigger.

#### Algorithm

1. Estimate tokens for messages, tool calls, and the tool schemas sent with the request
2. Pin first system message and first user task message (by role)
3. Preserve last *k* assistant exchanges (tool groups)
4. Insert RunningSummary
5. Escalate if needed: reduce tail, strip tool contents (header preserved)
6. If system + task + summary and tool schemas don't fit: `ContextOverflowError`

#### Integration

- Checked before every LLM call
- Cadence-based compaction if workspace is dirty
- If a cadence-only summary does not fit, retain the original fitting context and retry later
- Emits `CompactionEvent`
- On overflow: engine exits with ERROR

The engine reserves up to one quarter of the context remaining after tool
schemas for the response, capped by `BudgetConfig.max_output_tokens` (4,096 by
default), and sends that limit to the provider. Token counts are heuristics,
not provider tokenizer results, so this is not a guarantee that a request fits
the model's actual context window.

---

## Runners (Execution Isolation)

Every runner's `close()` must return `True` to confirm cleanup, including when
there is nothing to clean up. The engine treats any other result or exception as
unconfirmed cleanup and will not publish a successful result. Custom runners
that previously returned `None` must return `True` after successful cleanup.
An unexpected command-runner exception or malformed result also stops the run,
since the engine cannot tell whether a process was started or its cleanup completed.

### NativeRunner

- Direct subprocess execution
- Path jail enforced on host
- Used mainly for local dev

### WSLRunner

- Commands executed inside WSL
- Files remain Windows-native
- Path translation via `wslpath`
- The helper is a Linux child subreaper; each command runs in a fresh session, and its descendant tree is killed/reaped after normal exit, timeout, cancellation, or control-pipe closure
- Timeout and cancellation travel through a control pipe; cleanup failure returns `KILL_FAILED`
- WSL has no resource cgroups and is not a security boundary against same-user code that attacks the helper

### DockerRunner (Paranoid / CI / Sandbox)

#### Key Properties

- A fresh container is created for each command and removed immediately after it finishes, including on timeout or MCP request cancellation
- The MCP `SandboxManager` and its `DockerRunner` object can live across calls; the Docker container does not
- Cleanup must confirm `docker rm -f`; failure returns `KILL_FAILED`, retains the container ID, and blocks reuse
- A failed or malformed `docker create` response retains the generated name for cleanup; a missing name does not confirm removal when creation may still be in flight
- Any unexpected leftover container is removed before a new one is created
- Platform-aware mounts and user mapping

#### Security Defaults

- `--network none`
- `--read-only` (workspace mount is still RW)
- `--cap-drop ALL`
- `--security-opt no-new-privileges`
- Non-root user (when supported)
- Resource limits (CPU, memory, PIDs)

#### CLI Integration

```bash
operator-harness run "task" --runner docker
operator-harness run "task" --ci   # docker (unless --runner is set) + safe mode + JSON output + tight budgets
```

### Done-checks, tiers and isolated runs

- `operator_core/engine/checks.py` validates `--check` commands and bounds failure output. After the model calls `finish`, the engine runs the checks through the selected runner; a failure bounces back to the model (up to `--check-rounds`) and a run that still fails ends `check_failed`, never `success`.
- `operator_core/tiers.py` maps `--tier` (`trusted`, `standard`, `contained`, `isolated`) to runner, approval mode and check requirements, and rejects combinations it cannot satisfy.
- `operator_core/isolated_workspace.py` copies the project to a disposable workspace, snapshots candidates for each check round, and exports a Git binary patch after checks and cleanup. `apply-isolated-patch` verifies a baseline fingerprint before applying.

See `docs/isolated-runs.md` for behavior and limits.

---

## MCP Server

### Purpose

Expose Operator capabilities to external clients (e.g., Claude Code) over MCP
(Model Context Protocol, JSON-RPC over HTTP).

### Security

- Bearer token auth
- Per-client rate limiting (token bucket, keyed by token[:16] or client IP)
- Request size caps
- JSON-RPC envelope validation
- No filesystem or command access unless sandbox explicitly enabled

### Server Modes

| Mode | Chat Tools | Sandbox Tools | Use Case |
|------|-----------|--------------|----------|
| Chat only | `ask_model`, `chat_reset`, `model_status` | -- | LLM proxy |
| Sandbox only | -- | `sandbox_exec`, `sandbox_read`, `sandbox_write`, `sandbox_list`, `sandbox_patch` | Claude Code workspace |
| Both | All 8 tools | All 8 tools | Full integration |

---

## Chat Runtime (MCP Chat Only)

Separate from AgentEngine. Provides multi-session, multi-provider chat with budgets.

### Features

- In-memory sessions with per-session locking
- Context pruning (deterministic message trimming)
- Token estimation
- Multi-layer budgets: per request, per session, per provider
- Session TTL (24h) + LRU eviction (max 200 sessions)

---

## Sandbox Tools (MCP, Claude Code Integration)

### SandboxManager

- Owns DockerRunner + workspace
- Serializes all operations with `asyncio.Lock`
- Workspace root safety: rejects symlinks, dangerous roots (platform-aware)
- Closes container on shutdown

### Tools

| Tool | Description | Safety |
|------|-------------|--------|
| `sandbox_exec` | Run argv command inside Docker | `cmd: list[str]` (no shell parsing), timeout capped at 300s |
| `sandbox_read` | Read file from workspace | 512KB cap, binary detection, line-based pagination |
| `sandbox_write` | Atomic write to workspace | 500KB cap, UTF-8 only, rename-atomic (not crash-durable) |
| `sandbox_list` | List directory contents | Max 500 entries, sorted, with metadata |
| `sandbox_patch` | Exact-once find/replace | Uniqueness check, SHA-256 hashes (12 hex), size caps |

All host-side I/O is path-jailed. All responses include structured `data` alongside MCP text content.

---

## Provider Support

- Ollama (local)
- OpenAI-compatible APIs (RunPod, Together, vLLM, etc.)
- Anthropic API (Claude)
- Text-tool fallback for small models (strict + gated)

Provider keys normalized and canonicalized.

---

## Core API Version Contract

`CORE_API_VERSION = 1` (defined in `operator_core/version.py`).

Stable surfaces: event schemas, tool schemas, CLI exit codes, policy modes, budget fields, run log format.

Unstable surfaces: provider adapter internals, doctor check set, compaction heuristics, human-readable text formatting.

The version is emitted in `run_start` events, reported by `operator-harness doctor`, and exposed via the MCP server's `serverInfo`. `operator-harness replay --verify --strict` enforces version compatibility.

---

## Testing

- Unit, integration and adversarial suites under `tests/` (`uv run pytest -m "not integration"`)
- Adversarial security tests in `tests/adversarial/` (path fuzzing, policy bypass, prompt injection)
- Provider conformance harness (`operator-harness provider-validate`)
- Docker integration tests auto-skip if unavailable
- Determinism tests (byte-identical output)
- Crash recovery, timeout cleanup, and container-removal failure tests
- Concurrency smoke tests for sandbox serialization
- Run log integrity verification (`operator-harness replay --verify`): hash chain over run.jsonl, head printed at run end and anchored outside the workspace (`operator_core/chain.py`)

---

## Additional Subsystems

### Run Report (`operator_core/report.py`)

Deterministic, zero-LLM summary of a completed run. Reads only from the JSONL event log. Extracts: files touched, commands run, failures, errors, budget usage. Outputs human-readable text or JSON.

### Artifact Redaction (`operator_core/redaction.py`)

Pattern-based credential scrubbing for command output. Applied in-memory before disk writes. Covers AWS keys, GitHub tokens, JWTs, PEM blocks, connection strings, and more. Includes partial-PEM and binary-output warnings.

### Run Verification (`operator_core/verify.py`)

Integrity checking for run logs. Validates: event ID monotonicity, required fields, artifact hashes, malformed JSON, run_start/run_end presence, core_api_version compatibility.

### Provider Conformance (`operator_core/provider/validate.py`)

Deterministic test harness for validating provider tool-calling conformance. Tests: tool call shape, argument parsing, finish_reason normalization, streaming support. Oracle-based PASS/WARN/FAIL classification.

---

## Known Constraints / Explicit Non-Goals

- Operator does **not** use ChatGPT web scraping (ToS violation)
- Subscription chat credits cannot be proxied
- Context summaries are not model-generated
- Not a "personal AI OS" (PAI concepts intentionally kept separate)
- Atomic writes are rename-atomic but not crash-durable (no fsync)
