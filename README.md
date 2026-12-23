# operator-harness

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-cainky-operator-harness-04bc4403/badge.svg)](https://www.tensorblock.co/mcp/servers/github-cainky-operator-harness-04bc4403)

Run untrusted LLM coding agents against a project, and get back a **reviewed patch** instead of a modified working tree.

You give it a task and an acceptance command. The model works in a disposable, network-off Docker copy of your project. The model cannot declare itself done. Your `--check` command has to pass first. Every decision is written to a hash-chained, replayable JSONL log. It assumes the model is adversarial.

```bash
operator-harness run "fix the failing tests" \
  --tier isolated --yes --workspace ./project \
  --docker-image my-project-test-image \
  --check "pytest -q" --patch-out ../fix.patch
# review ../fix.patch, then:
operator-harness apply-isolated-patch ../fix.patch --workspace ./project
```

**What it defends against:** a model reading or writing outside the workspace (symlinks, junctions, UNC paths, drive letters, alternate data streams), touching secrets (`.env`, keys, credentials), running destructive commands, looping or running away on budget, leaking credentials into logs, and claiming success without proof.

**What it does not do:** the native Windows runner is a path jail plus command policy, not a kernel sandbox. It cannot fully eliminate TOCTOU races or kernel-level escapes. For container isolation use `--tier isolated` or `--runner docker` (network off, caps dropped, read-only root). Details and limits are in [SECURITY.md](SECURITY.md).

## Scope

The product is the **run loop**: engine, policy, runners, done-checks, isolated patch export, and the run log. Everything else is optional and documented separately:

| Component | Doc |
|---|---|
| Done-checks, tiers, isolated runs, patch export | [docs/isolated-runs.md](docs/isolated-runs.md) |
| Runners (native, WSL, Docker) and troubleshooting | [docs/runners.md](docs/runners.md) |
| Run logs, replay, tamper-evident hash chain | [docs/run-logs.md](docs/run-logs.md) |
| MCP server (sandbox tools for Claude Code) | [docs/mcp.md](docs/mcp.md) |
| Recipes | [docs/usage.md](docs/usage.md) |
| Design | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Threat model | [SECURITY.md](SECURITY.md) |

## Tested claims

| Claim | Where it is tested |
|---|---|
| Workspace path jail, symlink/junction/UNC/ADS rejection, reparse-point checks | `tests/tools/test_path_jail.py`, `tests/adversarial/test_path_fuzzing.py` |
| Sensitive path denylist (`.env`, keys, `.operatorignore`) | `tests/policy/test_sensitive.py` |
| Command classification and hard-deny, mode matrix | `tests/policy/test_policy_classifier.py`, `tests/policy/test_policy_engine.py`, `tests/adversarial/test_policy_bypass.py` |
| Prompt injection and non-interactive safety | `tests/adversarial/test_prompt_injection.py`, `tests/adversarial/test_non_interactive.py` |
| Credential redaction in command output | `tests/runlog/test_redaction.py` |
| Step / tool-call / wall-time / failure budgets and loop detection | `tests/engine/test_engine.py` |
| Done-checks gate `finish`; tiers reject unsatisfiable combinations | `tests/engine/test_done_checks.py`, `tests/engine/test_tiers.py`, `tests/isolated/test_isolated_workspace.py` |
| Deterministic run log, `CORE_API_VERSION = 1`, `replay --verify --strict` | `tests/runlog/test_verify.py`, `tests/runlog/test_golden.py`, `tests/engine/test_events.py` |
| Hash-chained run log: edits, deletions, reordering caught, including by the model mid-run | `tests/runlog/test_chain.py` |
| MCP server auth, rate limits, sandbox tools | `tests/mcp/test_mcp_server.py`, `tests/mcp/test_mcp_sandbox.py` |

## Quick start

```bash
git clone https://github.com/cainky/operator-harness && cd operator-harness
pipx install .          # or: uv tool install .
ollama pull qwen3.5:9b  # the default model
operator-harness doctor # verify Python, Docker, WSL, provider connectivity
operator-harness run "create a hello world Python script"
operator-harness run "add a /hello endpoint and run tests" --workspace ./my-repo
operator-harness run "run tests and fix failures" --ci --json
```

`--ci` uses the Docker runner unless you pass `--runner` explicitly, plus safe mode, JSON output and tight budgets. For the recommended review-first workflow, see [docs/isolated-runs.md](docs/isolated-runs.md).

Requirements: Python 3.11+, a model provider (Ollama, OpenAI-compatible, or Anthropic), Docker for container isolation. The optional MCP sandbox server needs `pipx install ".[mcp]"` (from the checkout) and Docker. The package is not on PyPI; install from the repository.

## Safety model

Every model-requested action passes through several layers before reaching the OS:

1. **Path jail**: all file operations validated against the workspace root. Symlinks, junctions, UNC paths, drive letters, and ADS are rejected. Incremental reparse-point checks mitigate TOCTOU.
2. **Policy engine**: classifies commands as allowlisted, unknown, dangerous or hard-denied. See Modes below. Prompts are denied when non-interactive, and hard-deny always blocks.
3. **Sensitive path denylist**: file tools block `.env`, `id_rsa`, `.git/config`, credential files, etc. Extended via `.operatorignore` (gitignore syntax). Commands can still access any files in the mounted workspace; keep secrets outside it.
4. **Output redaction**: `--redact-artifacts` scrubs AWS keys, GCP keys, GitHub tokens, JWTs, PEM blocks, and connection strings from command output before it is logged and before the model sees it.
5. **Runner isolation**: the Docker runner adds `--network none`, `--cap-drop ALL`, `--read-only`, `--security-opt no-new-privileges`, and CPU/memory/PID limits.
6. **Budgets**: caps on steps, tool calls, wall time, and failure count, with loop detection. Wall time is checked between actions and limits command timeouts; in-progress filesystem work and resource cleanup can finish after the deadline.
7. **Process cleanup**: native Windows commands run in a Job Object (Unix commands use their own process group); WSL runs a helper that reaps descendants. This is process supervision, not a security boundary. See [docs/runners.md](docs/runners.md).

Cancelling a run waits for an in-progress file operation to finish; a write, patch, or deletion may still take effect. See [SECURITY.md](SECURITY.md) for the full threat model.

## Modes: Safe / Normal / YOLO

| Mode | File writes | Commands | Dangerous commands |
|------|-------------|----------|-------------------|
| **Safe** | Prompt/deny | Prompt/deny | Prompt/deny |
| **Normal** (default) | Allow | Allow (allowlisted) | Prompt |
| **YOLO** | Allow | Allow | Prompt (denied when non-interactive); hard-deny always blocked |

A run is non-interactive when `--json` or `--ci` is used (there is no TTY check). Every prompt then becomes a denial (`USER_NOT_AVAILABLE` to the model). YOLO requires `--tier isolated`: `--mode yolo` without `--yes` is an error, `--yes` selects YOLO only with `--tier isolated`, and `--yes` with `--mode safe` is an error. An unknown `--mode` value is an error.

## Commands

| Command | Purpose |
|---|---|
| `run "<task>"` (or `run -` for stdin) | Run a task. Key flags: `--workspace`, `--mode`, `--tier`, `--runner`, `--check`, `--patch-out`, `--max-steps`, `--timeout`, `--json`, `--ci` |
| `apply-isolated-patch <patch> --workspace <dir>` | Apply a reviewed patch from an isolated run |
| `replay <run_id> [--verify [--strict] [--expect-head H]]` | Replay a run, or verify its integrity |
| `report <run_id> [--json]` | Deterministic summary: files, commands, failures, checks, budget (no LLM calls) |
| `explain <run_id>` | Step-by-step explanation of a run |
| `list [--limit N]` | List recent runs |
| `config` | Show defaults |
| `doctor [--verbose]` | Environment diagnostics |
| `provider-validate --provider P --model M` | Check a provider's tool-calling conformance |
| `mcp-serve` | Start the MCP sandbox server; requires `--sandbox-workspace` ([docs/mcp.md](docs/mcp.md)) |
| `--version` | Print version |

`report` marks each file or command attempt `success: true`/`false` when a result was recorded and `null` when it is unavailable; a failed operation may still have had partial effects. Configured completion checks are reported as `passed`, `failed`, `not_run`, or `interrupted`. Older logs without a check outcome do not establish whether checks were configured. For isolated runs, reports show the source workspace separately from the disposable workspace.

### Security flags

| Flag | Effect |
|------|--------|
| `--mode safe` | Prompt/deny on all mutations and commands |
| `--runner docker` | Container isolation for all commands |
| `--ci` | Docker (unless `--runner` is set) + safe mode + JSON output + tight budgets |
| `--redact-artifacts` | Scrub credentials from command output before it is logged or shown to the model |
| `--allow-sensitive` | Override the sensitive path denylist (use with caution) |
| `--docker-network none` | No network access from container (default) |
| `--docker-cpus 2`, `--docker-mem 2g`, `--docker-pids 512` | Docker command resource bounds; memory swap is disabled at the memory limit |

### JSON output

`--json` prints JSONL events to stdout only; human output goes to stderr: `operator-harness run "..." --json | jq -c .`

### Configuration

Configuration comes from CLI flags, then defaults. Environment variables are not a general config source. Only `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` (used when `--api-key` is not given; `OPENAI_API_KEY` is only sent for `openai/` models or `https://api.openai.com`, so other endpoints need `--api-key`) and `APPDATA` / `XDG_CONFIG_HOME` (global ignore file location) are read.

| Setting | CLI flag | Default |
|---------|----------|---------|
| Model | `--model` | `ollama/qwen3.5:9b` |
| Mode | `--mode` | `normal` |
| Max steps | `--max-steps` | `50` |
| Timeout | `--timeout` | `600` (seconds) |
| Estimated context budget | `--context-tokens` | `16000` |
| Response token cap | `--output-tokens` | `4096` |

The engine reserves up to one quarter of the context remaining after tool schemas for a response, capped by `--output-tokens`. Token counts are estimates; use limits appropriate for the selected model.

## v1 Core API guarantees

`CORE_API_VERSION = 1` defines a stable interface. These will not change without a major version bump:

| Surface | Guarantee |
|---------|-----------|
| Event schemas | Field names, types, and semantics in `run.jsonl` |
| Tool schemas | Tool names, parameter names and types |
| CLI exit codes | Numeric exit codes and their meanings |
| Policy modes | `safe`, `normal`, `yolo` semantics |
| Budget fields | `max_steps`, `max_tool_calls`, `max_wall_time_s` enforcement |
| Run log format | JSONL structure, `run_start`/`run_end` envelope |

The opt-in spend feature (`x402_pay` tool, `--max-spend-usd`, `max_spend_usd` budget field, `spend` event, `total_spend_usd` in `run_end`) was removed and is no longer part of the contract.

**Unstable** (may change between minor releases): provider adapter internals, doctor check set, compaction heuristics, human-readable text formatting. Minor releases may add event types, tools, or CLI flags without bumping the version. Log readers should check `core_api_version` in `run_start`; `replay --verify --strict` errors on unsupported versions.

## Non-goals

Operator intentionally does **not**:

- Generate model-based summaries (compaction is deterministic, not LLM-driven)
- Provide a chat UI or web interface
- Manage model downloads or training
- Auto-retry failed runs with different strategies
- Implement agent memory across runs
- Scrape or proxy subscription chat credits
- Proxy model calls for other agents (the MCP server serves sandbox tools only)

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE) and [CONTRIBUTING.md](CONTRIBUTING.md).
