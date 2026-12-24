# Architecture

operator-harness runs an untrusted agent on a copy of a project and returns a patch. This page explains how the pieces fit. For what is protected, see [SECURITY.md](SECURITY.md).

```
operator-harness run --tier isolated
  |
  +- isolated workspace   copies the project
  |
  +- engine               asks the model for the next step, and repeats
  |    +- provider        Ollama, OpenAI-compatible, Anthropic
  |    +- policy          allow, ask or refuse
  |    +- tools           read, write, edit, list, delete, patch files
  |    +- runner          run commands: Docker, native or WSL
  |    +- run log         one event per line, hash-chained
  |
  +- checks               your commands, each on its own copy of a snapshot
  |
  +- patch                exported from the snapshot that passed
```

## Principles

- **Do not rely on the model behaving.** Every action is validated, and the container limits what validation misses.
- **Fail closed.** A limit, a malformed response or unconfirmed cleanup ends the run. Nothing is silently truncated, repaired or downgraded.
- **Be deterministic.** Summaries, reports and explanations come from recorded facts, never from a model.

## Code map

| Path in `operator_core/` | Job |
|---|---|
| `cli.py`, `cli_support/` | Commands and their options |
| `isolated_workspace.py` | Copy, snapshot, patch export and apply |
| `tiers.py` | Which runner, mode and checks a tier requires |
| `engine/` | The run loop, limits, checks, context compaction |
| `policy/` | Command classification, modes, approval prompts |
| `sensitive.py`, `path_jail.py`, `workspace_guard.py` | Which files and folders are off limits |
| `tools/` | File tools and native command execution |
| `runners/` | Docker, WSL and native runners |
| `provider/` | Model servers, tool-call parsing, `provider-validate` |
| `run_log.py`, `chain.py`, `verify.py`, `events.py` | Writing and verifying logs |
| `report.py`, `explain.py` | Reading logs |
| `redaction.py` | Removing credentials from output |
| `doctor.py` | Setup diagnostics |
| `mcp/` | Optional MCP server |

## The run loop

Each step checks the limits, compacts the context if needed, asks the model, validates every tool call in the answer, and only then runs them in order. An answer that was cut off is discarded and asked for again. `finish`, `need_input` and `abort` must be the only call in an answer. Models that write a tool call as text get it parsed if it is a single, valid call.

`finish` starts the checks. A failure goes back to the model as the result of its `finish` call.

Ollama is called through its own API, because its OpenAI-compatible one cannot set the context size: it uses the server's default, often 4,096 tokens, and fails on longer requests.

## Isolated workspace

One walk over the project (`_validated_tree`) decides what belongs to it. The copy, the snapshot, the patch and the fingerprint of the original all use that walk, so they cannot disagree. The fingerprint is stored in the patch and compared when it is applied. Git creates and applies the patch with project attributes and configuration disabled, so the bytes that were checked are the bytes that arrive.

## Runners

A runner executes one command and must confirm that its processes are gone. `close()` returns `True` only when cleanup is confirmed. Anything else, an exception included, ends the run without a patch.

- **Docker:** a new container per command. A heartbeat file lets the container stop itself if the harness dies.
- **Native:** a job object on Windows, a process group elsewhere.
- **WSL:** a small helper inside the distribution starts the command, cleans up after it and sends a receipt.

## Context compaction

When the conversation passes 75% of the context budget, older messages are replaced by a summary of recorded facts: files read and changed, commands, failures. The task, the most recent exchanges (up to half the budget) and any failed check are kept. If that is still too large, more is dropped in fixed steps, and in the end the run stops with an error. Token counts are estimates.

## Stable interfaces

`CORE_API_VERSION = 1` covers these. Breaking changes raise it:

- Run log: JSONL events, their fields and meaning
- Tool names and parameters offered to the model
- Exit codes ([list](docs/usage.md#ci-and-scripts))
- The modes `safe`, `normal` and `yolo`
- Enforcement of `max_steps`, `max_tool_calls` and `max_wall_time_s`

New events, tools and options can appear at any time. Provider internals, `doctor` checks, compaction and human-readable text can change. Log readers should check `core_api_version` in `run_start`; `replay --verify --strict` does.
