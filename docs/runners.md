# Runners and troubleshooting


Operator supports pluggable command execution backends via the Runner abstraction.

## Native (default)

```bash
operator-harness run "task" --runner native
```

- Direct subprocess execution on the host OS
- Path jail enforcement via workspace validation
- Policy engine classification for dangerous commands
- No OS-level sandboxing (see `SECURITY.md`)

## WSL (Windows only)

```bash
operator-harness run "task" --runner wsl --wsl-distro Ubuntu
```

- Executes commands inside Windows Subsystem for Linux
- Automatic path translation (Windows <-> WSL)
- Same path jail and policy enforcement as native
- Requires WSL2 with Python 3.x installed in the distro
- Use `operator-harness doctor` to verify WSL readiness

## Docker

```bash
operator-harness run "task" --runner docker --docker-image python:3.11-slim
```

- **Defense-in-depth**: commands run inside ephemeral containers
- Workspace mounted at `/workspace` (only directory accessible)
- Network isolation by default (`--network none`)
- Read-only root filesystem, `--cap-drop ALL`, `--security-opt no-new-privileges`
- Fresh container per command; cleanup failure returns `KILL_FAILED` and blocks reuse until removal succeeds. Workspace files persist; background processes and container-local state do not
- Container destroyed when each command finishes
- Blast radius contained even if policy misclassifies a command

| Runner | Isolation | Performance | Use case |
|--------|-----------|-------------|----------|
| Native | Path jail + policy | Fastest | Trusted personal workspace |
| WSL | Path jail + policy | Fast | Linux tooling on Windows |
| Docker | Container boundary | Moderate | Broader adoption, CI, paranoid mode |

## Troubleshooting

### "YOLO requires --yes in non-interactive"

`--mode yolo` requires both `--yes` and `--tier isolated`, along with that tier's workspace, patch, and check options. Otherwise use `--mode normal` or `--mode safe`.

### TIMEOUT and KILL_FAILED

- `TIMEOUT`: command exceeded its time limit and Operator confirmed process cleanup.
- `KILL_FAILED`: Operator could not confirm process-tree cleanup. The direct command may still be running, a Windows Job Object may have refused both termination and close, or WSL may have left Linux processes running after `wsl.exe` exited. The run stops for safety; this can happen even if the direct command already exited.

Command timeouts include runner setup; Docker also counts time waiting for the
runner. A setup operation already in progress may finish after the deadline.
Operator avoids starting the expired command and removes any Docker container;
cleanup can also extend the time before the result is returned.

### Provider errors / tool JSON errors

Completed provider responses must include a recognized finish reason. Responses
with a missing or unknown reason are rejected rather than executing their tools;
configure compatible servers to return a valid completion reason.

If the model returns malformed tool arguments:

- Operator will request correction and retry until the protocol violation budget is exceeded.
- Check logs for `"Malformed JSON"` messages.

### Ollama not responding

Run `operator-harness doctor` to check provider connectivity. Ensure Ollama is running:

```bash
ollama serve
```
