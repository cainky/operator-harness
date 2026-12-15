# Usage Recipes

Common patterns for using Operator effectively.

## Development workflows

### Refactor with tests

```bash
operator-harness run "refactor the authentication module to use dependency injection, ensure all tests pass" \
  --workspace ./my-project
```

### Add a new endpoint

```bash
operator-harness run "add a POST /api/users endpoint that creates a user, include validation and tests" \
  --workspace ./backend
```

### Fix failing tests

```bash
operator-harness run "the tests in tests/test_auth.py are failing, investigate and fix" \
  --workspace ./project
```

### Fix lint errors

```bash
operator-harness run "fix all ruff lint errors" --workspace ./project
```

## Safe exploration

### Review unfamiliar code

```bash
operator-harness run "explain the architecture of this codebase" \
  --workspace ./unknown-repo \
  --mode safe
```

Safe mode prevents mutations, so the agent can only read and explain.

### Audit dependencies

```bash
operator-harness run "list all dependencies and check for known vulnerabilities" \
  --workspace ./project \
  --mode safe
```

## CI/CD integration

### Non-interactive test runner

```bash
operator-harness run "run the test suite and report results" \
  --workspace . \
  --yes \
  --json \
  --timeout 300
```

- `--yes`: Confirm YOLO mode (dangerous commands still prompt, and are denied under `--json`)
- `--json`: Output JSONL to stdout for parsing
- `--timeout`: Set appropriate timeout for CI

### Parse results in CI

```bash
#!/bin/bash
operator-harness run "run tests" --yes --json > run.jsonl 2>run.log

# Check exit code
if [ $? -eq 0 ]; then
  echo "Tests passed"
else
  echo "Tests failed, check run.log"
  cat run.log
fi

# Extract final message
jq -r 'select(.event == "run_end") | .final_message' run.jsonl
```

## Working with run logs

### List recent runs

```bash
operator-harness list
operator-harness list --limit 50
```

### Replay a run

```bash
operator-harness replay 20261210_143022_a1b2c3
```

Runs live in `<workspace>/.runs/<run_id>/`. `replay`, `list`, `report` and `explain` read `./.runs` by default; pass `--runs-dir` otherwise.

### Extract events with jq

```bash
# Get all tool calls
cat .runs/20261210_143022_a1b2c3/run.jsonl | jq 'select(.event == "tool_call")'

# Get final message
cat .runs/20261210_143022_a1b2c3/run.jsonl | jq -r 'select(.event == "run_end") | .final_message'

# Get tool call durations
cat .runs/20261210_143022_a1b2c3/run.jsonl | jq 'select(.event == "tool_result") | {tool, duration_ms}'
```

## Stdin input

### Pipe task from file

```bash
operator-harness run - < task.md --workspace ./project
```

### Heredoc task

```bash
operator-harness run - --workspace ./project << 'EOF'
1. Read the README.md
2. Summarize the project structure
3. List the main entry points
EOF
```

## Environment-specific examples

### Python project

```bash
operator-harness run "add type hints to all functions in src/ and run mypy" \
  --workspace ./python-project
```

### Node.js project

```bash
operator-harness run "upgrade all dependencies to latest versions and fix any breaking changes" \
  --workspace ./node-project
```

### Rust project

```bash
operator-harness run "add error handling with thiserror to the parser module" \
  --workspace ./rust-project
```

## Troubleshooting runs

### Check doctor output

```bash
operator-harness doctor --verbose
```

### Review run output

`tool_result` events in `run.jsonl` record a one-line summary of each tool call (exit code, error code and message). Full command stdout/stderr is shown to the model but not saved; `artifacts/` is created empty.

```bash
cat .runs/20261210_143022_a1b2c3/run.jsonl | jq 'select(.event == "tool_result")'
```

### Debug with replay

```bash
operator-harness replay 20261210_143022_a1b2c3
# Read through the events to find where things went wrong
```

## MCP server

### Start the MCP server

```bash
operator-harness mcp-serve --model ollama/qwen2.5-coder:14b
```

This listens on 127.0.0.1 only. To serve other machines, set a cryptographically random token of at least 32 bytes in `OPERATOR_HARNESS_MCP_TOKEN` and pass `--host`; a missing or shorter token is refused for non-loopback binds. The endpoint uses plain HTTP, so use an encrypted private network such as Tailscale or put it behind a TLS-terminating proxy.

### Use with a different provider

```bash
# OpenAI
export OPENAI_API_KEY="..."
operator-harness mcp-serve --model openai/gpt-4o

# Anthropic
export ANTHROPIC_API_KEY="..."
operator-harness mcp-serve --model anthropic/claude-3-5-sonnet
```

### Connect from Claude Code

```bash
claude mcp add --transport http operator-sandbox \
  http://localhost:8741/mcp \
  --header "Authorization: Bearer mysecret"
```

Or manually add to `~/.claude.json`:

```json
{
  "mcpServers": {
    "operator-sandbox": {
      "type": "http",
      "url": "http://localhost:8741/mcp",
      "headers": {"Authorization": "Bearer mysecret"}
    }
  }
}
```

Use `ask_model` to query your configured model. Use `sandbox_read`, `sandbox_write`, and related tools for workspace operations. `sandbox_exec` runs commands in Docker with the command classifier. Allowlisted commands run; dangerous, unknown, and hard-denied commands return `POLICY_DENIED`. MCP has no confirmation channel, so use an interactive Operator session for commands that need approval.

The container can read every file in its mounted workspace. Keep credentials outside that directory; the file-tool denylist does not constrain code run with `sandbox_exec`.

### Monitor usage

The `model_status` tool returns live stats:

- Active sessions and capacity (max_sessions, session_ttl_s)
- Per-provider token usage (prompt, completion, total)
- Eviction counter for debugging disappeared sessions

### Session management

Sessions persist across calls using `session_id`. To clear a session:

Use the `chat_reset` tool with the session ID.

Sessions are automatically evicted after 24 hours of inactivity or when the 200-session cap is reached (oldest evicted first).

## Deploying MCP server on a homelab

Full walkthrough for running the MCP sandbox server on an always-on Linux machine (e.g. homelab) and connecting to it from Claude Code over Tailscale.

### Prerequisites

- Linux server with Docker installed
- Tailscale on both server and client
- SSH access to the server

### 1) Install uv and clone

```bash
ssh user@your-server.tail1234.ts.net

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env

# Clone and install
git clone git@github.com:your-org/operator.git ~/operator
cd ~/operator
uv sync --all-extras
```

### 2) Pull the Docker image

```bash
docker pull python:3.11-slim
```

### 3) Create workspace directory

```bash
mkdir -p ~/operator-sandbox
```

### 4) Generate a bearer token

```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

Save the output — you'll need it for both the server and client config. Put it in a file only your user can read, so it never appears on a command line:

```bash
printf 'OPERATOR_HARNESS_MCP_TOKEN=%s\n' "<token>" | sudo tee /etc/operator-mcp.env >/dev/null
sudo chmod 600 /etc/operator-mcp.env   # systemd reads it as root
```

### 5) Create systemd service

Create `/etc/systemd/system/operator-mcp.service`:

```ini
[Unit]
Description=Operator MCP Server
After=network.target docker.service
Requires=docker.service

[Service]
Type=simple
User=your-user
Group=your-user
WorkingDirectory=/home/your-user/operator
EnvironmentFile=/etc/operator-mcp.env
Environment=PATH=/home/your-user/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ExecStart=/home/your-user/.local/bin/uv run operator-harness mcp-serve \
  --sandbox-workspace /home/your-user/operator-sandbox \
  --host 0.0.0.0 \
  --port 8741
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Then enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable operator-mcp
sudo systemctl start operator-mcp
sudo systemctl status operator-mcp
```

### 6) Verify from client

```bash
curl -s -X POST http://your-server.tail1234.ts.net:8741/mcp \
  -H "Authorization: Bearer YOUR_TOKEN_HERE" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

Should return 5 sandbox tools.

### 7) Configure Claude Code

```bash
claude mcp add --transport http operator-sandbox \
  http://your-server.tail1234.ts.net:8741/mcp \
  --header "Authorization: Bearer YOUR_TOKEN_HERE"
```

Restart Claude Code. The sandbox tools will appear automatically.

### Updating

```bash
ssh user@your-server.tail1234.ts.net \
  "cd ~/operator && git pull && sudo systemctl restart operator-mcp"
```

### Checking logs

```bash
ssh user@your-server.tail1234.ts.net "sudo journalctl -u operator-mcp -f"
```

### Sandbox defaults

| Setting | Default | Override flag |
|---------|---------|-------------|
| Docker image | `python:3.11-slim` | `--sandbox-image` |
| Network | `none` (isolated) | `--sandbox-network` |
| Memory | `512m` | `--sandbox-memory` |
| CPUs | `1` | `--sandbox-cpus` |
| PID limit | `256` | (hardcoded) |

The direct Docker runner used by `--runner docker` and `--ci` defaults to 2 CPUs, 2 GiB of memory, and 512 processes. Raise these with `--docker-cpus`, `--docker-mem`, and `--docker-pids` for larger workloads.

See `SECURITY.md` for the full Docker security defaults and supported configurations table.

## Tips

1. **Start specific**: "Fix the bug in auth.py line 42" works better than "fix all bugs"
2. **Use Safe mode first**: When exploring unfamiliar code, start with `--mode safe`
3. **Set appropriate timeouts**: Long-running tests need `--timeout 600` or more
4. **Review run logs**: Check `tool_result` events in `run.jsonl` when commands fail
5. **Use JSON output in scripts**: `--json` gives machine-parseable output
6. **MCP server auth**: The server is loopback-only unless you set `OPERATOR_HARNESS_MCP_TOKEN` and `--host`
