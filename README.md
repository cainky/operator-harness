# operator-harness

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-cainky-operator-harness-04bc4403/badge.svg)](https://www.tensorblock.co/mcp/servers/github-cainky-operator-harness-04bc4403)

Run an untrusted coding agent on your project and get back a **patch to review** instead of a modified working tree.

```bash
cd my-project
operator-harness run "fix the failing tests" --tier isolated \
  --docker-image my-test-image --check "python -m pytest -q"
```

```
Checks: passed

cart.py | 4 ++--
 1 file changed, 2 insertions(+), 2 deletions(-)
Patch written to /home/me/my-project-20261223_215659.patch
```

Read the patch, then apply it:

```bash
operator-harness apply-isolated-patch ../my-project-20261223_215659.patch
```

What happens in between:

1. The project is copied. The model works on the copy, in Docker containers without a network. Your files are not mounted.
2. The model cannot declare itself done. Your `--check` command has to pass first, on a read-only snapshot, and that snapshot becomes the patch.
3. Every decision goes into a hash-chained log you can replay and verify.

It assumes the model is adversarial. Limits are in [SECURITY.md](SECURITY.md).

## Install

Requires Python 3.11+, Git, Docker, and a model: Ollama, any OpenAI-compatible server, or Anthropic. The package is not on PyPI.

```bash
git clone https://github.com/cainky/operator-harness && cd operator-harness
uv tool install .        # or: pipx install .
ollama pull qwen3.5:9b   # the default model; choose another with --model
operator-harness doctor  # checks Docker, the model server and the rest
```

The containers have no network, so `--docker-image` must already contain your test tools and dependencies. Run one of these in the project folder:

```bash
# Python: add your own dependencies to the pip line
printf 'FROM python:3.11-slim\nRUN pip install pytest\n' | docker build -t my-test-image -

# Node: then use --check "npm test"
printf 'FROM node:22-slim\nCOPY package*.json /\nRUN npm ci --prefix /\n' | docker build -t my-test-image -f - .
```

## Commands

| Command | Purpose |
|---|---|
| `run "<task>"` (or `run -` for stdin) | Run a task |
| `apply-isolated-patch <patch> [--workspace <dir>]` | Apply a reviewed patch |
| `report <run_id> [--json]` | What the run did: files, commands, failures, checks, budget |
| `explain <run_id>` | Why the run stopped and what to do next |
| `replay <run_id> [--verify [--strict] [--expect-head H]]` | Replay the log, or verify its integrity |
| `list`, `config`, `doctor` | Recent runs, defaults, environment diagnostics |
| `provider-validate --provider P --model M` | Check a model's tool-calling |
| `mcp-serve --sandbox-workspace <dir>` | Optional: sandbox tools for other agents ([docs/mcp.md](docs/mcp.md)) |

Isolated runs keep their logs in `.operator-runs` beside the patch, other runs in `<workspace>/.runs`; pass that folder as `--runs-dir` to the log commands.

`run` options, with defaults:

| Option | Default | |
|---|---|---|
| `--tier` | none | `isolated` returns a patch. Without it, the run **edits the workspace directly** on your machine ([tiers](docs/isolated-runs.md#tiers)) |
| `--check` | none | Command that must pass before the run can succeed (repeatable; required for `isolated`) |
| `--workspace` | current folder (isolated), else a new folder | Project to work on |
| `--patch-out` | beside the workspace | Where the patch goes; selects `--tier isolated` |
| `--model`, `--base-url`, `--api-key` | `ollama/qwen3.5:9b` | `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` are used when `--api-key` is not given |
| `--max-steps`, `--timeout` | `50`, `600` s | Budgets; the run also stops on loops and repeated failures |
| `--context-tokens`, `--output-tokens` | `16000`, `4096` | Estimated context budget and response cap |
| `--mode` | see below | How much needs your approval |
| `--json` | off | Events as JSONL on stdout, everything else on stderr |
| `--ci` | off | `--json`, Docker, 20 steps, 300 s |
| `--redact-artifacts` | off | Scrub credentials from command output before it is logged or shown to the model |

`OPENAI_API_KEY` is only sent for `openai/` models or to `https://api.openai.com`. Other settings are not read from the environment.

## Approvals

| Mode | File writes | Commands | Dangerous commands |
|------|-------------|----------|-------------------|
| `safe` | Ask | Ask | Ask |
| `normal` (default) | Allow | Allow if allowlisted, else ask | Ask |
| `yolo` (default with `--tier isolated`) | Allow | Allow | Ask |

Some commands, such as `shutdown` or `sudo`, are always refused. When nobody can answer (`--json`, `--ci`, or no terminal), asking means refusing. So `--ci` without `--tier isolated`, which uses `safe`, can read files but cannot change or run anything. `yolo` is refused outside `--tier isolated`.

## Documentation

| | |
|---|---|
| [docs/isolated-runs.md](docs/isolated-runs.md) | Checks, tiers, and what a patch can carry |
| [docs/usage.md](docs/usage.md) | Recipes: CI, scripts, logs |
| [docs/runners.md](docs/runners.md) | Native, WSL and Docker; troubleshooting |
| [docs/run-logs.md](docs/run-logs.md) | Log format, hash chain, verification |
| [SECURITY.md](SECURITY.md) | Threat model and known limits |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Design |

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
