# Security

operator-harness assumes the model is hostile. This page says what is enforced, by what, and where it stops.

**In short:** use `--tier isolated`. The container is the boundary, and your review of the patch is the decision. Everything else on this page adds safety but is not a sandbox. It is built for a developer's machine or CI, not for hosting strangers' code.

| Setup | Boundary | For |
|---|---|---|
| `--tier isolated` | Docker, on a copy. Your files change only when you apply the patch | Untrusted models and code |
| `--runner docker`, `--tier contained` | Docker, with your files mounted read-write | Code you can restore |
| MCP server | Docker, one folder mounted read-write | Other agents |
| Native or WSL runner | **None.** Path and command rules only | Models and tasks you trust |

## Isolated runs

- The original project is never mounted. Each command gets a new container without a network.
- Steps in the copy are approved automatically, because the patch is what you approve. Dangerous commands still ask, and are refused when nobody can answer.
- Tool caches, `node_modules` and virtual environments never enter the copy, the checks or the patch. A planted `.pyc` or package cannot influence a check or reach your project.
- The patch is exactly the snapshot that passed your checks. Each check runs on its own copy of it, so nothing a check does can change the patch or another check. Applying it is refused if the project changed since the run started, or if it would write through a link or into `.git`.
- **A report given with `--issue` is hostile input.** The model is told so, but may obey it anyway. What protects you is that the containers have no network, credentials or original files. The report can still ask for harmful code in the patch.
- **The agent can change the tests it is judged by.** Read the patch.
- Credential files that Git does not track, such as `.env`, are not copied. The run names them. The list is under [Sensitive files](#what-is-checked-on-every-action); `--allow-sensitive` copies them.
- **Everything else is copied, also files Git ignores.** Commands can read them, and the model sees command output. To leave out other untracked files, name them in `.operatorignore`.

## What is checked on every action

**File tools** stay inside the workspace. `..`, absolute paths, drive letters, UNC paths, alternate data streams, Windows device names (`NUL`, `CON`), symbolic links and junctions are refused. Files are opened relative to already opened folders, so swapping a folder for a link during an operation does not lead outside. Files with more than one hard link are not read.

**Sensitive files** are refused by the file tools in every mode: environment files, private keys and keystores, cloud and tool credentials, Git configuration and hooks, Terraform state, password databases, and the harness's own logs. The full list is `BUILTIN_DENY` in [`sensitive.py`](operator_core/sensitive.py). Add your own patterns in a `.operatorignore` file (gitignore syntax) in the workspace. `--allow-sensitive` turns this off. It does not restrict what a command reads.

**Commands** are sorted into four groups before they run ([`classifier.py`](operator_core/policy/classifier.py)). What happens then depends on the [mode](docs/usage.md#approvals).

| Group | Examples |
|---|---|
| Known safe | `pytest`, `npm test`, `cargo test` |
| Unknown | any program not listed |
| Dangerous, always asks | inline scripts and shells, `rm -rf`, `curl`, `ssh`, package launchers such as `npx`, publishing, Docker commands, most Git commands, batch files, Windows service changes |
| Always refused | `sudo`, `su`, `runas`, `shutdown`, `reboot`, `format`, `diskpart`, `dd`, `mkfs`, `fdisk` and similar |

The rules also apply to commands behind wrappers (`env`, `timeout`, `xargs`, `cmd /c`, `uv run`, `npx`) and to Windows spellings of a name. Many Git commands count as dangerous because a repository's configuration can make them start programs.

**Approval prompts** show the full command or path, and up to 2,000 characters of content. Control and invisible characters are shown as escapes, so a model cannot hide or redraw part of a prompt.

**Limits** cover steps, time, tool calls, failures, repeated steps, command output (1 MB per stream) and model responses (1 MiB).

**Logs** are chained, so later changes are detected ([run logs](docs/run-logs.md)).

**Secrets in output.** `--redact-artifacts` removes known credential formats from command output before the model or the log sees it: AWS, Google, Azure, GitHub, GitLab, Slack, Stripe, npm and Hugging Face tokens, `sk-` keys, JWTs, bearer and basic auth headers, private key blocks, passwords in URLs and connection strings, and values assigned to names like `password` or `client_secret`. It is off by default and works on patterns, so it can miss some.

## Docker settings

| Setting | Value |
|---|---|
| Network | `none` |
| Capabilities | all dropped, `no-new-privileges` |
| System files | read-only |
| CPU, memory, processes | 2, 2 GB without swap, 512 (MCP: 1, 512 MB, 256) |
| User | not root for `isolated` and `contained`. Otherwise your user, or the image's user on Windows |

A new container runs each command and is removed afterwards, also after a timeout. If removal cannot be confirmed, the run stops with `KILL_FAILED`. If the harness itself is killed, a watchdog ends the container; a container that never started is removed by the next Docker run.

## Known limits

- **Docker is not perfect isolation.** Kernel and Docker vulnerabilities apply.
- **There is no disk quota.** A command can fill the disk through the workspace.
- **Command rules are a speed bump.** `pytest` or `npm run` execute whatever the project contains, and an unknown program can do anything. Only a container limits that.
- **Native and WSL commands run as you**, with network access. They get a reduced environment without your tokens. A process on Linux or macOS can escape cleanup by starting its own session.
- **Another process running as you** can interfere with the workspace, saved log values or helper processes. The harness does not defend against that.
- **Mounted folders are fully readable by commands.** Workspaces with files hard-linked from outside are refused for Docker, as are system folders, your home folder and anything above it.
- **The log proves that something changed**, but cannot prevent it or restore the original. With native or WSL, compare it with the value printed at the end of the run.
- **Redaction** does not join a secret that is split over two outputs.
- **Cancelling** waits for a file operation that is in progress. It may still take effect.

## What is logged

Tasks, tool names, file paths, commands, one-line results, timing, token counts, the output of failed checks, and the first 100 characters of text the model writes to a file. Known credential formats in commands and file text are masked. Not logged: environment variables, files the model reads, other command output, and the arguments of your checks. Review a log before you share it.

## MCP server

- Listens on `127.0.0.1` only, unless you set `--host`. Any other address needs a token of at least 32 bytes. Without a token, any local process can use it.
- Prefer `OPERATOR_HARNESS_MCP_TOKEN` over `--token`: other users can see command lines.
- It speaks plain HTTP. Put it behind an encrypted network or a TLS proxy.
- Web pages cannot drive it: foreign `Origin` headers, content types other than JSON, and (without a token) foreign `Host` headers are refused.
- Requests are limited in rate, number (64 at once), size (1 MB), time (30 seconds to send) and JSON depth, and validated before any tool runs.
- Operations run one at a time per server. Two servers on the same folder do not coordinate.

## Where this is tested

| Protection | Tests |
|---|---|
| Isolated copies and patches | `tests/isolated/`, `tests/cli/test_cli_isolated_docker.py` |
| Checks and tiers | `tests/engine/test_done_checks.py`, `tests/engine/test_tiers.py` |
| Path rules | `tests/tools/test_path_jail.py`, `tests/tools/test_anchored_fs.py`, `tests/adversarial/test_path_fuzzing.py` |
| Sensitive files | `tests/policy/test_sensitive.py` |
| Command rules | `tests/policy/`, `tests/adversarial/test_policy_bypass.py` |
| Hostile bug reports | `tests/cli/test_issue.py`, `tests/cli/test_cli_isolated_docker.py` |
| Prompt injection, unattended runs | `tests/adversarial/test_prompt_injection.py`, `tests/adversarial/test_non_interactive.py` |
| Redaction | `tests/runlog/test_redaction.py`, `tests/runlog/test_redaction_patterns.py` |
| Log chain | `tests/runlog/test_chain.py`, `tests/runlog/test_verify.py` |
| MCP server | `tests/mcp/` |

## Reporting a problem

Open a GitHub issue. If the details would put users at risk, leave them out and ask for a private way to send them.
