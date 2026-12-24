# operator-harness

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-cainky-operator-harness-04bc4403/badge.svg)](https://www.tensorblock.co/mcp/servers/github-cainky-operator-harness-04bc4403)

Run a coding agent you don't trust on your project, and get back a **patch to review**. Your files are not touched until you apply it.

The agent works on a copy, inside Docker containers without a network. It is only done when *your* test command passes. Every step is logged.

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

> [!IMPORTANT]
> Without `--tier isolated`, the agent edits your files directly and runs commands on your machine.

## Set up

You need Python 3.11+, Git, Docker, and a model: Ollama (the default), any OpenAI-compatible server, or Anthropic.

**1. Install**

```bash
git clone https://github.com/cainky/operator-harness && cd operator-harness
uv tool install .        # or: pipx install .
ollama pull qwen3.5:9b
operator-harness doctor  # checks Docker, the model and the rest
```

**2. Build an image with your test tools.** The containers have no network, so nothing can be installed during a run. In your project folder:

```bash
# Python (add your own dependencies)
printf 'FROM python:3.11-slim\nRUN pip install pytest\n' | docker build -t my-test-image -

# Node (then use --check "npm test")
printf 'FROM node:22-slim\nCOPY package*.json /\nRUN npm ci --prefix /\n' | docker build -t my-test-image -f - .
```

**3. Run the command at the top.** To use another model, add for example `--model anthropic/<name>` or `--model openai/<name>`, with the key in `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`.

## Commands

| Command | What it does |
|---|---|
| `run "<task>"` | Run a task. `run --help` lists all options |
| `apply-isolated-patch <patch>` | Apply a patch you reviewed |
| `report <run_id>` | What a run did: files, commands, failures, checks |
| `explain <run_id>` | Why a run stopped, and what to try next |
| `replay <run_id>` | Show the full log; `--verify` checks that nobody changed it |
| `list` | Recent runs |
| `doctor` | Check your setup |
| `provider-validate` | Check whether a model handles tool calls correctly |
| `mcp-serve` | Optional: offer the sandbox to other agents ([docs](docs/mcp.md)) |

## What it does not do

- It does not make a passing check proof. The agent can edit tests too, so read the patch.
- It is not a chat interface, and it does not download models, retry failed runs or remember earlier ones.

## More

- [User guide](docs/usage.md): checks, approvals, CI, logs, troubleshooting
- [Security](SECURITY.md): what is protected, and the known limits
- [Architecture](ARCHITECTURE.md): how it works, and which interfaces are stable
- [Runners](docs/runners.md): running without isolation, or in WSL
- [Run logs](docs/run-logs.md): format and tamper checks

AGPL-3.0-or-later. See [LICENSE](LICENSE) and [CONTRIBUTING.md](CONTRIBUTING.md).
