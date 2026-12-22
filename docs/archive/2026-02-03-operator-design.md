# Operator: Local-First AI Agent Runtime

## Overview

Operator is a CLI-first local agent runtime that provides OpenClaw-class capabilities with full data control. It runs offline by default, supports local LLMs via Ollama, and enforces strict safety guardrails.

**Goals:**
- Full control over data (offline/local-first)
- Sophisticated multi-step task execution
- Strict safety boundaries (workspace jail, policy engine)
- Debuggable and replayable runs
- Clean seams for future UI/API layers

## Architecture

```
┌─────────────────────────────────────────────┐
│                   CLI                        │
│        (operator-harness run, operator-harness replay)             │
├─────────────────────────────────────────────┤
│               Agent Engine                   │
│   (step loop, budgets, state, events)        │
├─────────────────────────────────────────────┤
│              LLM Provider                    │
│      (OpenAI-compatible, Ollama)             │
├─────────────────────────────────────────────┤
│                 Tools                        │
│  (filesystem, command, policy enforcement)   │
├─────────────────────────────────────────────┤
│             Sandbox Runner                   │
│      (native subprocess / WSL2 / Docker)     │
└─────────────────────────────────────────────┘
```

### Directory Layout

```
runs/
  {run_id}/
    run.jsonl          # Event log (append-only)
    config.json        # Frozen config at run start
    artifacts/
      {step_id}-{tool_call_id}-{tool}-stdout.txt
      {step_id}-{tool_call_id}-{tool}-result.json
      ...

workspace/             # Separate from runs/
  {timestamp}/         # Or user-specified path
    ...                # Agent working files
```

---

## Section 1: Budget & Kill Switch System

### Hard Limits

| Budget | Default | Flag |
|--------|---------|------|
| `max_steps` | 50 | `--max-steps` |
| `max_tool_calls` | 100 | `--max-tool-calls` |
| `max_wall_time_s` | 600 | `--timeout` |
| `max_output_bytes` | 1MB/cmd | config |
| `max_file_write_bytes` | 500KB/write | config |
| `max_consecutive_failures` | 5 | config |
| `max_total_failures` | 20 | config |
| `max_tool_calls_per_step` | 8 | config |
| `max_protocol_violations` | 3 | config |

### Budget Enforcement

- Check budgets BEFORE each tool execution (not after)
- On budget exceeded: write `run_end` event, flush partial results, exit with code 4
- Ctrl+C: graceful stop (finish current tool) then force kill on second press

---

## Section 2: Tools & Sandbox Interface

### Tool Set

| Tool | Purpose | Dangerous? |
|------|---------|------------|
| `list_dir` | List directory contents | No |
| `read_file` | Read file (line ranges) | No |
| `write_file` | Create/overwrite file | Safe mode prompts |
| `apply_patch` | Apply unified diff | Safe mode prompts |
| `delete_file` | Delete single file | Normal mode prompts |
| `run_cmd` | Execute command | Depends on command |
| `finish` | Declare task complete | No |
| `need_input` | Request user clarification | No |
| `abort` | Abandon task | No |

### Sandbox Runner Interface

```python
class SandboxRunner(Protocol):
    def exec_process(self, argv: list[str], cwd: Path, env: dict, timeout_s: int) -> CmdResult
    def read_bytes(self, path: Path, max_bytes: int) -> bytes
    def write_bytes_atomic(self, path: Path, data: bytes) -> None
    def list_dir(self, path: Path) -> list[DirEntry]
    def remove(self, path: Path) -> None
```

**Implementations:**
- `NativeRunner` (Phase 1): Windows subprocess + path jail
- `WSLRunner` (Phase 2): Execute via `wsl.exe`, workspace mounted

---

## Section 3: Engine Stop Contract

### Stop Tools

- `finish(result, next_steps?)` - task complete
- `need_input(question, choices?)` - blocked, need user clarification
- `abort(reason)` - task cannot be completed

### Rules

1. Stop tools must be the ONLY tool call in the response
2. Explicit finish required by default (`--implicit-finish` to allow no-tool-call exits)
3. Invalid tool JSON: retry once with correction prompt, then error exit

### Stop Logic

```
parse response
  ├─ parse error → retry once → error exit if fails
  ├─ has tool_calls?
  │    ├─ is finish/need_input/abort?
  │    │    ├─ only tool call? → validate → stop
  │    │    └─ multiple calls? → reject, ask to resend
  │    └─ normal tools → execute → continue loop
  └─ no tool_calls
       ├─ --implicit-finish? → treat as final (success)
       └─ else → reject, ask to call finish
```

### Loop Detection

- Hash of `(tool_name, canonicalized_args)` for last 3 calls
- Same hash 3x → stop with exit code 3

### Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success (finish called) |
| 1 | Error (parse, provider, tool error) |
| 2 | Needs input (need_input called) |
| 3 | Loop detected |
| 4 | Budget exceeded |
| 5 | User abort (Ctrl+C) |
| 6 | Protocol violation |
| 7 | Model aborted (abort tool) |

---

## Section 4: Policy Engine & Modes

### Modes

| Mode | Flag | Behavior |
|------|------|----------|
| Normal | default | Proceed silently, prompt for dangerous |
| Safe | `--safe` | Prompt before any mutation |
| YOLO | `--yes` | Skip all prompts (except hard-deny) |

### Mode Matrix

| Tool | YOLO | Normal | Safe |
|------|------|--------|------|
| `list_dir` | allow | allow | allow |
| `read_file` | allow | allow | allow |
| `write_file` | allow | allow | prompt |
| `apply_patch` | allow | allow | prompt |
| `delete_file` | allow | prompt | prompt |
| `run_cmd` (allowlisted) | allow | allow | prompt |
| `run_cmd` (unknown) | allow | prompt | prompt |
| `run_cmd` (dangerous) | prompt | prompt | prompt |
| `run_cmd` (hard-deny) | block | block | block |

### Command Classification

**Allowlist (argv-based matchers):**
- `python`, `uv`, `pytest`, `ruff`, `mypy`, `black`
- `git` with subcommand in `{status, diff, log, add, commit}`
- `node`, `npm test`, `cargo check`, `cargo test`

**Hard-deny (requires `--allow-unsafe-system`):**
- `format`, `diskpart`, `bcdedit`
- Commands with `sudo` or admin elevation

**Dangerous (always prompts):**
- `rm -rf`, `del /s`, `Remove-Item -Recurse -Force`
- `git push --force`, `git reset --hard`
- Shell invocations: `cmd /c`, `powershell -Command`, `bash -c`
- Network tools: `curl`, `wget`, `ssh`

### Non-Interactive Behavior

| Mode | `--yes` | Prompt needed | Behavior |
|------|---------|---------------|----------|
| Normal | No | Yes | Return `USER_NOT_AVAILABLE` |
| Safe | No | Any mutation | Deny with error |
| YOLO | No | N/A | Error: requires --yes |
| Any | Yes | Any | Allow (except hard-deny) |

---

## Section 5: Windows Path Jail

### Validation Algorithm

```python
# Step 0: Reject dangerous prefixes
- Reject NUL bytes
- Reject any `:` (blocks ADS and drive paths)
- Reject: \\?\, \\.\, \\, //, leading \, ^[A-Za-z]:

# Step 1: Parse as pure relative path
- Reject if absolute
- Reject if '..' or '.' in parts
- Cap depth at 50

# Step 2: Incremental reparse point check
- Walk from workspace_root through each component
- If exists and is_reparse_point: deny

# Step 3: Containment check
- Resolve final path
- Use normcase + normpath + commonpath
- Verify final is under workspace_root
```

### Attacks Blocked

- `..` traversal
- Symlink/junction escape
- UNC paths (`\\server\share`)
- Alternate data streams (`file:stream`)
- Drive-relative paths (`C:foo`)
- Case manipulation

---

## Section 6: Event Schema

### Event Types

| Event | When |
|-------|------|
| `run_start` | Run begins |
| `model_request` | Sending to LLM |
| `model_response` | LLM returns |
| `tool_call` | Tool invocation starts |
| `tool_result` | Tool completes |
| `policy_decision` | Policy gate triggered |
| `user_prompt` | User prompted |
| `user_response` | User answered |
| `budget_check` | Budget state after step |
| `error` | Any error |
| `run_end` | Run completes |

### Key Fields

Every event includes:
- `event_id` (monotonic)
- `run_id`
- `timestamp` (ISO 8601)
- `step_id` (optional for run-level events)
- `span_id`, `parent_span_id` (for correlation)

### run_start Event

```json
{
  "event": "run_start",
  "schema_version": "1.0",
  "run_id": "abc123",
  "tool_schema_hash": "def456...",
  "workspace_root": "./workspace-20240115",
  "mode": "normal",
  "model": "ollama/qwen2.5-coder:14b",
  "continued_from": null
}
```

### Redaction Rules

- Message content: never logged inline (use artifacts)
- Args with `password`, `token`, `secret`, `key`: `[REDACTED]`
- Environment: only names logged
- Paths: workspace-relative

---

## Section 7: Provider Abstraction

### Interface

```python
class LLMProvider(Protocol):
    async def chat_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tool_choice: str | dict | None = None,
    ) -> CompletionResult
```

### Normalization

| Issue | Handling |
|-------|----------|
| Legacy `function_call` | Convert to `tool_calls` |
| Tool args as dict vs string | Always parse to dict, keep raw |
| Finish reason varies | Normalize to enum + keep raw |
| Usage optional | `Usage | None` |
| Empty content | Normalize to `None` |

### Retry Policy

| Error | Retry? | Max |
|-------|--------|-----|
| Rate limit (429) | Yes, backoff | 3 |
| Server error (5xx) | Yes, backoff | 2 |
| Timeout | Yes | 1 |
| Invalid JSON body | Yes | 1 |

---

## Section 8: Context Management

### Message Structure

```
SYSTEM (fixed): role, rules, tool schemas
USER: task
ASSISTANT (running summary): what's done, plan, file index
TOOL RESULT (role="tool"): structured results
ASSISTANT (tool calls)
... (recent window, last 3-5 exchanges)
```

### Tool Result Summarization

| Tool | Strategy |
|------|----------|
| `read_file` | First 80 + last 40 lines, hash |
| `write_file` | "Wrote N bytes, hash=X" |
| `apply_patch` | "+X/-Y lines, hash=X" |
| `list_dir` | First 30 + count if >50 |
| `run_cmd` (success) | Exit 0 + last 100 lines |
| `run_cmd` (failure) | Exit N + last 200 lines + stderr head/tail |

### Compaction Thresholds

```python
CONTEXT_BUDGET = 12000  # tokens (conservative)

if estimated > 0.75 * BUDGET:
    compact_to_summary()  # Update running summary, drop old

if estimated > 0.90 * BUDGET:
    emergency_compact()   # Summary + last 1 exchange only
```

### Running Summary

Engine-authored (not model-generated):
- Completed actions list
- Workspace file index (path, lines, hash, modified_at_step)
- Last known errors
- Pending approvals
- Next step hint

---

## Section 9: Engine State Machine

```
INIT → READY → THINKING → DISPATCH
                              │
        ┌─────────────────────┼─────────────────────┐
        ↓                     ↓                     ↓
    EXECUTING              DONE/NEEDS_INPUT      ERROR
        │
        ↓
    CHECK_BUDGETS → (loop back to READY or stop)
```

### Tool Execution

- Sequential by default (no parallel)
- Policy check before each tool
- Budget check before each tool
- On denied: `stop_on_denied_in_batch=true` in Safe mode

### Partial Failure Handling

| Scenario | Behavior |
|----------|----------|
| Tool N fails | Continue remaining; model sees all results |
| User denies | Continue; model sees "user denied" |
| Budget exceeded | Stop immediately; flush partial results |
| Hard deny | Skip tool; continue others |

---

## Section 10: Tool Implementations

### apply_patch

- Atomic: temp file + `Path.replace()`
- `expected_hash` validation
- UTF-8 only (Phase 1); reject non-UTF8 with `UNSUPPORTED_ENCODING`
- Preserve original line endings (CRLF/LF round-trip)
- No fuzz matching (Phase 1)

### write_file

- Atomic via temp + `Path.replace()`
- Create parent dirs if needed
- Max size cap enforced

### read_file

- Line range support: `start_line`, `max_lines`
- Binary detection (NUL bytes in first 8KB)
- Stream hash of full file (chunked)
- Track `lines_in_excerpt` (not total unless scanned)
- Detect line endings: CRLF, LF, mixed

### run_cmd

- Stream stdout/stderr via background threads to ring buffer + artifact
- No `communicate()` then truncate (OOM risk)
- Windows: `CREATE_NEW_PROCESS_GROUP` + `taskkill /T /F` for tree kill
- Graceful then force on timeout/interrupt
- Environment scrubbing (minimal safe env)

---

## Section 11: Tool Schemas

All schemas use:
- `additionalProperties: false`
- Explicit `required` fields
- `minLength` on paths
- `maxLength` caps on content
- Conservative `pattern` on paths (no `:`, `\\`, leading `/`)

### Example: run_cmd

```json
{
  "name": "run_cmd",
  "parameters": {
    "type": "object",
    "properties": {
      "cmd": {
        "type": "array",
        "items": {"type": "string", "minLength": 1, "maxLength": 256},
        "minItems": 1,
        "maxItems": 32
      },
      "cwd": {"type": "string", "default": "."},
      "timeout_s": {"type": "integer", "minimum": 1, "maximum": 300, "default": 60}
    },
    "required": ["cmd"],
    "additionalProperties": false
  }
}
```

---

## Section 12: CLI UX

### Commands

```
operator-harness run <task>           # Execute task
operator-harness run - < task.md      # Read from stdin
operator-harness replay <run_id>      # Replay run log
operator-harness list                 # List recent runs
operator-harness config               # Show config
```

### Key Flags

```
--workspace, -w PATH       Workspace directory
--model, -m MODEL          Model (default: ollama/qwen2.5-coder:14b)
--mode MODE                safe | normal (default: normal)
--yes, -y                  Skip prompts (YOLO mode)
--dry-run                  Simulate mutations
--max-steps N              Step budget
--timeout SECONDS          Wall time limit
--json                     JSONL output to stdout
--continue RUN_ID          Resume previous run
```

### --json Contract

- stdout: JSONL events only
- stderr: progress, prompts, human messages
- If prompt needed + non-interactive + no --yes: emit `prompt_skipped` event, return `USER_NOT_AVAILABLE`

### --continue Rules

- Only if previous run ended with exit 2, 4, or 5
- Reuses workspace
- Creates new run_id with `continued_from` metadata

---

## Future Phases

### Phase 2: Voice I/O (from voxcode)
- `--voice` mode for hands-free operation
- faster-whisper for local transcription
- edge-tts for spoken output

### Phase 3: Web UI
- FastAPI backend + WebSocket streaming
- Same engine, different interface

### Phase 4: WSL2 Runner
- Paranoid mode with true isolation
- Workspace mounted into WSL

### Phase 5: Notifications
- Telegram fallback for long tasks
- Config in `~/.operator/config.toml`

---

## Implementation Order

1. CLI scaffolding + run logging + event types
2. Path jail + filesystem tools (safety first)
3. Policy engine + prompt UI
4. run_cmd with streaming + process management
5. Provider abstraction + Ollama
6. Engine loop + stop contract + budgets
7. Context management + compaction
8. Replay/resume
