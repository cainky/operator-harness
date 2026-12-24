# Runners

A runner is where commands execute. `--tier isolated` always uses Docker, so you only need this page for runs that work directly on your files.

| `--runner` | Commands run | Protection |
|---|---|---|
| `native` (default) | on your machine | File tools stay in the workspace, and commands are checked against rules. Not a sandbox |
| `wsl` | in WSL, on Windows | Same as native. Commands can still reach `/mnt/c` |
| `docker` | in a new container each time | No network, no privileges, read-only system, only the workspace mounted |

```bash
operator-harness run "add type hints to src/" --workspace . --check "python -m mypy src"
operator-harness run "add type hints to src/" --workspace . --runner docker --docker-image my-test-image
operator-harness run "add type hints to src/" --workspace . --runner wsl --wsl-distro Ubuntu
```

**Docker.** Workspace files persist between commands. Everything else in the container is gone, including background processes. The settings are in [SECURITY.md](../SECURITY.md#docker-settings).

**WSL.** Needs WSL 2 with Python 3 in the distribution. Windows paths are translated for you.

**Timeouts.** A command that runs out of time ends as `TIMEOUT`, and its processes are stopped. If that cannot be confirmed, the result is `KILL_FAILED` and the run stops. Time spent starting a container counts.
