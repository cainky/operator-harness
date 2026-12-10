# Operator Architecture

## What Operator Is

Operator is a secure, deterministic agent runtime designed for real execution (files + commands), not just chat.
It prioritizes defense-in-depth, auditability, and correctness under adversarial conditions.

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

WORKSPACE STATE:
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

1. Estimate tokens on actual message list
2. Pin first system message and first user task message (by role)
3. Preserve last *k* assistant exchanges (tool groups)
4. Insert RunningSummary
5. Escalate if needed: reduce tail, strip tool contents (header preserved)
6. If system + task + summary don't fit: `ContextOverflowError`

#### Integration

- Checked before every LLM call
- Cadence-based compaction if workspace is dirty
- Emits `CompactionEvent`
- On overflow: engine exits with ERROR

---

## Runners (Execution Isolation)

### NativeRunner

- Direct subprocess execution
- Path jail enforced on host
- Used mainly for local dev

### WSLRunner

- Commands executed inside WSL
- Files remain Windows-native
- Path translation via `wslpath`
- Same semantics as NativeRunner

### DockerRunner (Paranoid / CI / Sandbox)

#### Key Properties

- Lazy container creation
- Container reused across commands
- Taint-on-timeout: recreate next exec
- Crash recovery (detect dead container)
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

- 1,300+ tests total
- 76+ adversarial security tests (path fuzzing, policy bypass, prompt injection)
- Provider conformance harness (`operator-harness provider-validate`)
- Docker integration tests auto-skip if unavailable
- Determinism tests (byte-identical output)
- Crash recovery and timeout/taint tests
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
