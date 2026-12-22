# MCP server


Operator includes an MCP (Model Context Protocol) server that exposes chat completions and/or sandbox tools, allowing other AI agents (like Claude Code) to use your local LLMs and get a sandboxed workspace.

The server listens on 127.0.0.1 by default. Binding any other address (`--host 0.0.0.0`) requires a bearer token of at least 32 bytes; generate it with a cryptographically secure random source and pass it in `OPERATOR_HARNESS_MCP_TOKEN` rather than `--token`, because command lines are visible to other local users. MCP serves plain HTTP, so expose a non-loopback server only over an encrypted private network (such as Tailscale) or through a TLS-terminating proxy. Requests with a browser `Origin` header (unless allowed with `--allow-origin`) or a non-JSON content type are refused, so a web page cannot drive the server.

## Chat mode (LLM proxy)

```bash
export OPERATOR_HARNESS_MCP_TOKEN=$(python3 -c "import secrets; print(secrets.token_hex(32))")
operator-harness mcp-serve --model ollama/qwen2.5-coder:14b
```

## Sandbox mode (Claude Code workspace)

```bash
operator-harness mcp-serve --sandbox-workspace /opt/operator/sandbox
```

## Both (chat + sandbox)

```bash
operator-harness mcp-serve \
  --model ollama/qwen2.5-coder:14b \
  --sandbox-workspace /opt/operator/sandbox
```

## Connect from Claude Code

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

## Tools exposed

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

Sandbox file operations finish before the workspace is released to another request.
Cancelling a request does not undo a write or patch that has already started; check the
file before retrying.

## Features

- **Loopback by default**; any other bind address requires a bearer token
- **Remote token length floor**: non-loopback binds reject bearer tokens shorter than 32 bytes; configure a cryptographically random value
- **Bearer token auth** (`OPERATOR_HARNESS_MCP_TOKEN` or `--token`), compared in constant time
- **Model pinning**: clients get the operator's `--model` (plus any `--allow-model`), never a provider of their choosing, so they cannot spend an API key found in the server's environment
- **Browser guard**: foreign `Origin`, non-JSON `Content-Type` and (tokenless loopback) foreign `Host` headers are refused, which blocks cross-site requests and DNS rebinding
- **Per-client rate limiting** (token bucket, keyed by client)
- **Bounded HTTP requests** (64 active at once; 30-second body deadline; overflow or stalled uploads are rejected)
- **Three-layer budget enforcement**: per-request (byte cap), per-session (token + turn caps), per-provider (cumulative token cap with a planned-usage pre-check)
- **Context management**: deterministic message pruning (keeps system + most recent N messages), token budget trimming
- **Session bounds**: max 200 sessions, 24h TTL, LRU eviction with deterministic tie-breaking
- **Sandbox serialization**: asyncio.Lock prevents interleaved writes and race conditions
- **Workspace safety**: symlink rejection; roots, system folders and your home folder (or anything above it) are refused as workspaces

The session token budget limits the requested response after estimating the prompt.
Actual usage can exceed that estimate if the provider counts more prompt tokens or
returns more than requested; that usage is recorded and blocks later calls. If a
provider request fails or is cancelled without returning usage, the estimated
prompt and requested response allowance are charged because the provider may
have processed the request. This conservative estimate can exceed actual usage.
By default, each provider has a 2,000,000-token cap shared across its models and
sessions since the server started. Usage counters reset when the server restarts.
Use `--provider-token-limit` to set a different cap; a warning starts at 75%.
Python integrations that supply their own `BudgetPolicy` control provider caps explicitly.

## Server options

```
--port              Server port (default: 8741)
--host              Bind address (default: 127.0.0.1; anything else needs a token)
--token             Bearer token (env: OPERATOR_HARNESS_MCP_TOKEN, preferred)
--allow-origin      Browser origin allowed to call the server (repeatable)
--model             Default model (enables chat tools)
--base-url          Override provider base URL
--api-key           API key for provider
--allow-model       Extra provider/model clients may request (repeatable; default: only --model)
--provider-token-limit  Cumulative token cap per provider (default: 2000000)
--rate-limit        Requests per second limit (default: 10)
--max-context-messages  Max conversation messages to send (default: 12)
--log-prompts       Log raw prompt content (debug only)
--sandbox-workspace Enable sandbox tools with this workspace directory
--sandbox-image     Docker image for sandbox (default: python:3.11-slim)
--sandbox-network   Docker network for sandbox (default: none)
--sandbox-memory    Memory limit for sandbox (default: 512m)
--sandbox-cpus      CPU limit for sandbox (default: 1)
```

## Operating notes

### Use with a different provider

```bash
# OpenAI
export OPENAI_API_KEY="..."
operator-harness mcp-serve --model openai/gpt-4o

# Anthropic
export ANTHROPIC_API_KEY="..."
operator-harness mcp-serve --model anthropic/claude-3-5-sonnet
```

### Using the tools

Use `ask_model` to query your configured model. Use `sandbox_read`, `sandbox_write`, and related tools for workspace operations. `sandbox_exec` runs commands in Docker with the command classifier. Allowlisted commands run; dangerous, unknown, and hard-denied commands return `POLICY_DENIED`. MCP has no confirmation channel, so use an interactive Operator session for commands that need approval.

The container can read every file in its mounted workspace. Keep credentials outside that directory; the file-tool denylist does not constrain code run with `sandbox_exec`.

If an execution worker fails unexpectedly or returns an invalid result, the sandbox
blocks further commands and workspace access because cleanup cannot be confirmed.
Before restarting the server, verify that any affected command and container have
stopped. If container removal is the only unconfirmed cleanup, a workspace
request can retry it and resume access once removal is confirmed.

### Monitor usage

The `model_status` tool returns live stats:

- Active sessions and capacity (max_sessions, session_ttl_s)
- Per-provider token usage (prompt, completion, total)
- Eviction counter for debugging disappeared sessions

### Session management

Sessions persist across calls using `session_id`. Omit it to start a new session;
when supplied, it must be a nonempty Unicode string of at most 256 characters.
To clear a session:

Use the `chat_reset` tool with the session ID.

Idle sessions expire after 24 hours of inactivity and are removed when accessed or
during later cleanup. At the 200-session cap, the oldest idle session is evicted
first. Sessions in use are not evicted.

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
