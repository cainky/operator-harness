# operator-harness

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-cainky-operator-harness-04bc4403/badge.svg)](https://www.tensorblock.co/mcp/servers/github-cainky-operator-harness-04bc4403)

Local CLI runtime and MCP sandbox for running untrusted LLM coding tasks under deterministic path, command, budget and spend guardrails. It assumes the model is adversarial and records every decision in a replayable JSONL log.

**What it defends against:** a model reading or writing outside the workspace (symlinks, junctions, UNC paths, drive letters, alternate data streams), touching secrets (`.env`, keys, credentials), running destructive commands, looping or running away on budget, leaking credentials into logs, and paying for things it shouldn't.

**What it does not do:** the native Windows runner is a path jail plus command policy, not a kernel sandbox. It cannot fully eliminate TOCTOU races or kernel-level escapes. For container isolation use `--runner docker` (network off, caps dropped, read-only root). Details and limits are in [SECURITY.md](SECURITY.md).

| Claim | Where it is tested |
|---|---|
| Workspace path jail, symlink/junction/UNC/ADS rejection, reparse-point checks | `tests/test_path_jail.py`, `tests/adversarial/test_path_fuzzing.py` |
| Sensitive path denylist (`.env`, keys, `.operatorignore`) | `tests/test_sensitive.py` |
| Command classification and hard-deny, mode matrix | `tests/test_policy_classifier.py`, `tests/test_policy_engine.py`, `tests/adversarial/test_policy_bypass.py` |
| Prompt injection and non-interactive safety | `tests/adversarial/test_prompt_injection.py`, `tests/adversarial/test_non_interactive.py` |
| Credential redaction in command output | `tests/test_redaction.py` |
| Step / tool-call / wall-time / failure budgets and loop detection | `tests/test_engine.py` |
| Spend caps, payment policy, URL sanitizing, quote pinning, private-target refusal | `tests/test_spend.py` |
| Deterministic run log, `CORE_API_VERSION = 1`, `replay --verify --strict` | `tests/test_verify.py`, `tests/test_golden.py`, `tests/test_events.py` |
| Hash-chained run log: edits, deletions, reordering caught, including by the model mid-run | `tests/test_chain.py` |
| MCP server auth, rate limits, sandbox tools | `tests/test_mcp_server.py`, `tests/test_mcp_sandbox.py` |

## Quick start

### 1) Install

```bash
pipx install .
# or with uv:
uv tool install .
```

### 2) Verify environment

```bash
operator-harness doctor
operator-harness --version
```

### 3) Run a task

```bash
operator-harness run "create a hello world Python script"
```

### 4) Run with a workspace (existing repo)

```bash
operator-harness run "add a /hello endpoint and run tests" --workspace ./my-repo
```

### 5) CI / automation

```bash
operator-harness run "run tests and fix failures" --ci --json
```

`--ci` uses the Docker runner unless you pass `--runner` explicitly, plus safe mode, JSON output and tight budgets.

## Safety model

Operator assumes the LLM is **adversarial by default**. Every model-requested action passes through multiple defense layers before reaching the OS:

1. **Path jail** -- all file operations validated against the workspace root. Symlinks, junctions, UNC paths, drive letters, and ADS are rejected. Incremental reparse-point checks mitigate TOCTOU.
2. **Policy engine** -- classifies every command as safe/dangerous/hard-deny. Safe mode prompts on everything; Normal mode prompts on dangerous; YOLO allows most, but dangerous commands still prompt (denied when non-interactive) and hard-deny always blocks.
3. **Sensitive path denylist** -- file tools block access to `.env`, `id_rsa`, `.git/config`, credential files, etc. Extended via `.operatorignore` (gitignore syntax). Commands can still access any files in the mounted workspace; keep secrets outside it.
4. **Output redaction** -- `--redact-artifacts` scrubs AWS keys, GCP keys, GitHub tokens, JWTs, PEM blocks, and connection strings from command output before it is logged and before the model sees it.
5. **Runner isolation** -- Docker runner adds container-level containment: `--network none`, `--cap-drop ALL`, `--read-only`, `--security-opt no-new-privileges`.
6. **Budgets** -- hard caps on steps, tool calls, wall time, and failure count. Loop detection catches repetitive behavior.
7. **Process containment** -- every command runs windowless in a Windows Job Object (Unix: its own process group); nothing outlives its command.

See `SECURITY.md` for the full threat model.

## v1 Core API guarantees

Operator v1 (`CORE_API_VERSION = 1`) defines a stable interface. These will not change without a major version bump:

| Surface | Guarantee |
|---------|-----------|
| Event schemas | Field names, types, and semantics in `run.jsonl` |
| Tool schemas | Tool names, parameter names and types |
| CLI exit codes | Numeric exit codes and their meanings |
| Policy modes | `safe`, `normal`, `yolo` semantics |
| Budget fields | `max_steps`, `max_tool_calls`, `max_wall_time_s` enforcement. `max_spend_usd` is optional and absent unless set |
| Run log format | JSONL structure, `run_start`/`run_end` envelope |

**Unstable** (may change between minor releases): provider adapter internals, doctor check set, compaction heuristics, human-readable text formatting.

`operator-harness replay --verify --strict` validates logs against the current `CORE_API_VERSION` and will error on unsupported versions.

## Non-goals

Operator intentionally does **not**:

- Generate model-based summaries (compaction is deterministic, not LLM-driven)
- Provide a chat UI or web interface
- Manage model downloads or training
- Auto-retry failed runs with different strategies
- Implement agent memory across runs
- Scrape or proxy subscription chat credits

## Core commands

### `operator-harness run`

Run a task.

```bash
operator-harness run "fix the failing tests" \
  --workspace ./project \
  --mode normal \
  --max-steps 50 \
  --timeout 600
```

Task input options:

```bash
operator-harness run - < task.md
```

### `operator-harness replay`

Replay a prior run from the JSONL event log.

```bash
operator-harness replay <run_id>
operator-harness replay <run_id> --verify          # integrity check
operator-harness replay <run_id> --verify --strict  # strict mode (fails on version mismatch)
```

### `operator-harness report`

Generate a deterministic summary of a completed run (no LLM calls).

```bash
operator-harness report <run_id>
operator-harness report <run_id> --json
```

Shows: status, files touched, commands run, failures, errors, budget usage.

### `operator-harness explain`

Explain what happened in a run step-by-step.

```bash
operator-harness explain <run_id>
```

### `operator-harness list`

List recent runs.

```bash
operator-harness list
operator-harness list --limit 20
```

### `operator-harness config`

Show configuration.

```bash
operator-harness config
```

### `operator-harness doctor`

Environment and diagnostics.

```bash
operator-harness doctor
operator-harness doctor --verbose
```

### `operator-harness provider-validate`

Validate a provider's tool-calling conformance.

```bash
operator-harness provider-validate --provider ollama --model qwen2.5-coder:14b
operator-harness provider-validate --provider openai --model gpt-4 --api-key $KEY --json
```

### `operator-harness --version`

```bash
operator-harness --version
```

## Modes: Safe / Normal / YOLO

Operator uses a policy engine to gate mutations and dangerous commands.

| Mode | File writes | Commands | Dangerous commands |
|------|-------------|----------|-------------------|
| **Safe** | Prompt/deny | Prompt/deny | Prompt/deny |
| **Normal** (default) | Allow | Allow (allowlisted) | Prompt |
| **YOLO** | Allow | Allow | Prompt (denied when non-interactive); hard-deny always blocked |

Examples:

```bash
operator-harness run "refactor the module" --mode safe
operator-harness run "apply the patch and run tests" --yes   # YOLO
```

### Non-interactive behavior

There is no TTY check. A run is non-interactive when `--json` or `--ci` is used:

- **YOLO needs `--yes`**: `--mode yolo` without `--yes` is an error, `--yes` alone selects YOLO, and `--yes` with `--mode safe` is an error. An unknown `--mode` value is also an error.
- In a non-interactive run, every prompt becomes a denial (`USER_NOT_AVAILABLE` to the model), including dangerous commands in YOLO.

## Spend budget (`--max-spend-usd`, mock wallet)

`operator-harness run "..." --max-spend-usd 0.25` exposes an `x402_pay` tool and caps USD spent
through it. **Today the wallet is a mock ledger: no keys, no network, no real money.**
The seam is a `SignerBackend` (`quote()`, `authorize_and_pay()`, `balance_remaining()`) so a
real signer can later run in a separate OS process without engine changes.

- The pre-flight verdict (`ok` / `caution` / `do_not_pay`) comes from the wallet backend, never from the model.
- Policy: `do_not_pay` is a hard deny in every mode (even YOLO); `caution` always prompts (denied when non-interactive); `ok` is allowed, except Safe mode prompts.
- Two caps: the engine tracks spend per run, and the wallet enforces its own cap independently.
- Every attempt, including denied ones, writes a `spend` event (sanitized URL, verdict, policy decision, quoted/settled USD, network, pay_to, tx hash, settlement status). `operator-harness report` summarizes it.
- Optional real pre-flight checks with [paycheck-mcp](https://github.com/cainky/paycheck-mcp) (needs Node 18+). paycheck runs as a separate process; its answers are treated as untrusted text. See below.
- Without `--max-spend-usd` nothing changes: no new tool, no new fields in `run.jsonl`. The budget and `spend` event are additive (minor-release) under the v1 contract.

### Optional: real pre-flight checks with paycheck-mcp

```bash
npm install paycheck-mcp
operator-harness run "buy the data from https://seller.example/api" \
  --max-spend-usd 0.25 --spend-backend paycheck \
  --paycheck-server node_modules/paycheck-mcp/dist/server.js
```

The host sends one unpaid request to each seller URL the model picks (private and non-resolving hosts are refused first), and paycheck returns a verdict and a price. The child process gets a scrubbed environment. **Settlement is still a mock**: no keys exist anywhere yet.

## Security knobs

| Flag | Effect |
|------|--------|
| `--mode safe` | Prompt/deny on all mutations and commands |
| `--runner docker` | Container isolation for all commands |
| `--ci` | Docker (unless `--runner` is set) + safe mode + JSON output + tight budgets (shorthand) |
| `--redact-artifacts` | Scrub credentials from command output before it is logged or shown to the model |
| `--allow-sensitive` | Override the sensitive path denylist (use with caution) |
| `--docker-network none` | No network access from container (default) |
| `--docker-cpus 2`, `--docker-mem 2g`, `--docker-pids 512` | Bound Docker command resources by default; raise limits for larger workloads |

`.operatorignore` in the workspace root extends the sensitive path denylist using gitignore syntax.

## JSON output (`--json`)

For piping into other tools, `--json` prints **JSONL events to stdout only**. Human output goes to stderr.

```bash
operator-harness run "run the test suite" --json | jq -c .
```

## Run logs & artifacts

Each run writes a structured event log under the workspace (`<workspace>/.runs/<run_id>/`, with ids like `20261210_143022_a1b2c3`):

```
.runs/<run_id>/
  run.jsonl          # Event stream
  config.json        # Frozen run config
  artifacts/         # Created empty; nothing is written here yet
```

`replay`, `list`, `report` and `explain` read `./.runs` by default; pass `--runs-dir` to point elsewhere.

Use `operator-harness replay` for a human-friendly view, `operator-harness report` for a structured summary.

### Tamper-evident log

Every event line extends a SHA-256 hash chain that the harness keeps in memory as it writes. At the end of a run it prints the chain head to stderr and saves it as an anchor outside the workspace (`%LOCALAPPDATA%\operator-harness\anchors` on Windows, `~/.local/state/operator-harness/anchors` elsewhere; override with `OPERATOR_HARNESS_ANCHOR_DIR`):

```
run 20261210_143022_a1b2c3 log chain head 9f2c...e1 (anchor: ...)
```

`replay --verify` recomputes the chain and compares it with the anchor, or with the head you kept (`--expect-head 9f2c...e1`). Any edited, deleted, reordered or added line, including a model command rewriting `run.jsonl` during the run, makes it fail. If there is neither an anchor nor `--expect-head`, verify says integrity was NOT verified (and `--strict` fails), so deleting the anchor never makes a modified log look clean. With the native or WSL runner the anchor directory belongs to the same OS user as model commands, so the printed head (your terminal or CI log) is the copy to trust; with `--runner docker` the anchor is out of reach too.

## Configuration

Operator reads configuration from:

1. CLI flags (highest priority)
2. Defaults

Environment variables are not a general config source. Only `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` (provider key, used when `--api-key` is not given) and `APPDATA` / `XDG_CONFIG_HOME` (location of the global ignore file) are read. `operator-harness config` shows the defaults.

| Setting | CLI flag | Default |
|---------|----------|---------|
| Model | `--model` | `ollama/qwen2.5-coder:14b` |
| Mode | `--mode` | `normal` |
| Max steps | `--max-steps` | `50` |
| Timeout | `--timeout` | `600` (seconds) |

## Runners

Operator supports pluggable command execution backends via the Runner abstraction.

### Native (default)

```bash
operator-harness run "task" --runner native
```

- Direct subprocess execution on the host OS
- Path jail enforcement via workspace validation
- Policy engine classification for dangerous commands
- No OS-level sandboxing (see `SECURITY.md`)

### WSL (Windows only)

```bash
operator-harness run "task" --runner wsl --wsl-distro Ubuntu
```

- Executes commands inside Windows Subsystem for Linux
- Automatic path translation (Windows <-> WSL)
- Same path jail and policy enforcement as native
- Requires WSL2 with Python 3.x installed in the distro
- Use `operator-harness doctor` to verify WSL readiness

### Docker

```bash
operator-harness run "task" --runner docker --docker-image python:3.11-slim
```

- **Defense-in-depth**: commands run inside ephemeral containers
- Workspace mounted at `/workspace` (only directory accessible)
- Network isolation by default (`--network none`)
- Read-only root filesystem, `--cap-drop ALL`, `--security-opt no-new-privileges`
- Fresh container per command; workspace files persist, background processes and container-local state do not
- Container destroyed at run end
- Blast radius contained even if policy misclassifies a command

| Runner | Isolation | Performance | Use case |
|--------|-----------|-------------|----------|
| Native | Path jail + policy | Fastest | Trusted personal workspace |
| WSL | Path jail + policy | Fast | Linux tooling on Windows |
| Docker | Container boundary | Moderate | Broader adoption, CI, paranoid mode |

## Troubleshooting

### "YOLO requires --yes in non-interactive"

`--mode yolo` is an error without `--yes`. Pass `--yes`, or use `--mode normal`/`--mode safe`.

### TIMEOUT vs KILL_FAILED

- `TIMEOUT`: command exceeded timeout and Operator terminated it successfully.
- `KILL_FAILED`: command exceeded timeout and **survived kill attempts**. Operator stops the run for safety. This is rare but indicates a process that cannot be killed normally.

### Provider errors / tool JSON errors

If the model returns malformed tool arguments:

- Operator will request correction and retry until the protocol violation budget is exceeded.
- Check logs for `"Malformed JSON"` messages.

### Ollama not responding

Run `operator-harness doctor` to check provider connectivity. Ensure Ollama is running:

```bash
ollama serve
```

## MCP Server

Operator includes an MCP (Model Context Protocol) server that exposes chat completions and/or sandbox tools, allowing other AI agents (like Claude Code) to use your local LLMs and get a sandboxed workspace.

The server listens on 127.0.0.1 by default. Binding any other address (`--host 0.0.0.0`) requires a bearer token of at least 32 bytes; generate it with a cryptographically secure random source and pass it in `OPERATOR_HARNESS_MCP_TOKEN` rather than `--token`, because command lines are visible to other local users. MCP serves plain HTTP, so expose a non-loopback server only over an encrypted private network (such as Tailscale) or through a TLS-terminating proxy. Requests with a browser `Origin` header (unless allowed with `--allow-origin`) or a non-JSON content type are refused, so a web page cannot drive the server.

### Chat mode (LLM proxy)

```bash
export OPERATOR_HARNESS_MCP_TOKEN=$(python3 -c "import secrets; print(secrets.token_hex(32))")
operator-harness mcp-serve --model ollama/qwen2.5-coder:14b
```

### Sandbox mode (Claude Code workspace)

```bash
operator-harness mcp-serve --sandbox-workspace /opt/operator/sandbox
```

### Both (chat + sandbox)

```bash
operator-harness mcp-serve \
  --model ollama/qwen2.5-coder:14b \
  --sandbox-workspace /opt/operator/sandbox
```

### Connect from Claude Code

```bash
claude mcp add --transport http operator-sandbox \
  http://your-host:8741/mcp \
  --header "Authorization: Bearer YOUR_SECRET"
```

Or manually add to `~/.claude.json`:

```json
{
  "mcpServers": {
    "operator-sandbox": {
      "type": "http",
      "url": "http://your-host:8741/mcp",
      "headers": {"Authorization": "Bearer YOUR_SECRET"}
    }
  }
}
```

See `docs/usage.md` for a full deployment walkthrough.

### Tools exposed

**Chat tools** (when `--model` is set):

| Tool | Description |
|------|-------------|
| `ask_model` | Send a prompt to any configured provider, with session continuity |
| `chat_reset` | Clear a conversation session |
| `model_status` | Get provider status, usage, and session info |

**Sandbox tools** (when `--sandbox-workspace` is set):

| Tool | Description |
|------|-------------|
| `sandbox_exec` | Run an allowlisted command in Docker; dangerous, unknown, and hard-denied commands are refused because MCP cannot prompt |
| `sandbox_read` | Read a file from the workspace (path-jailed, binary detection) |
| `sandbox_write` | Write a file to the workspace (atomic, UTF-8 only, 500KB cap) |
| `sandbox_list` | List directory contents with metadata |
| `sandbox_patch` | Find-replace exactly one occurrence in a file |

### Features

- **Loopback by default**; any other bind address requires a bearer token
- **Remote token length floor**: non-loopback binds reject bearer tokens shorter than 32 bytes; configure a cryptographically random value
- **Bearer token auth** (`OPERATOR_HARNESS_MCP_TOKEN` or `--token`), compared in constant time
- **Model pinning**: clients get the operator's `--model` (plus any `--allow-model`), never a provider of their choosing, so they cannot spend an API key found in the server's environment
- **Browser guard**: foreign `Origin`, non-JSON `Content-Type` and (tokenless loopback) foreign `Host` headers are refused, which blocks cross-site requests and DNS rebinding
- **Per-client rate limiting** (token bucket, keyed by client)
- **Three-layer budget enforcement**: per-request (byte cap), per-session (token + turn caps), per-provider (rolling token cap with planned-spend pre-check)
- **Context management**: deterministic message pruning (keeps system + most recent N messages), token budget trimming
- **Session bounds**: max 200 sessions, 24h TTL, LRU eviction with deterministic tie-breaking
- **Sandbox serialization**: asyncio.Lock prevents interleaved writes and race conditions
- **Workspace safety**: symlink rejection; roots, system folders and your home folder (or anything above it) are refused as workspaces

### Server options

```
--port              Server port (default: 8741)
--host              Bind address (default: 127.0.0.1; anything else needs a token)
--token             Bearer token (env: OPERATOR_HARNESS_MCP_TOKEN, preferred)
--allow-origin      Browser origin allowed to call the server (repeatable)
--model             Default model (enables chat tools)
--base-url          Override provider base URL
--api-key           API key for provider
--allow-model       Extra provider/model clients may request (repeatable; default: only --model)
--rate-limit        Requests per second limit (default: 10)
--max-context-messages  Max conversation messages to send (default: 12)
--log-prompts       Log raw prompt content (debug only)
--sandbox-workspace Enable sandbox tools with this workspace directory
--sandbox-image     Docker image for sandbox (default: python:3.11-slim)
--sandbox-network   Docker network for sandbox (default: none)
--sandbox-memory    Memory limit for sandbox (default: 512m)
--sandbox-cpus      CPU limit for sandbox (default: 1)
```

## Upgrade policy

- `CORE_API_VERSION` increments only on breaking changes to stable surfaces.
- Minor releases may add new event types, tools, or CLI flags without bumping the API version.
- Log readers should check `core_api_version` in `run_start` events and warn on unrecognized versions.
- `operator-harness replay --verify --strict` enforces version compatibility.

## Requirements

- Python 3.11+
- Ollama (for local LLM inference)
- Docker (optional, for container isolation)
- For MCP server: `pip install "operator-harness[mcp]"` (adds starlette, uvicorn)

## License

AGPL-3.0-or-later -- see [LICENSE](LICENSE) for details.
