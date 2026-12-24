# MCP server


Operator includes an MCP (Model Context Protocol) server that exposes a sandboxed workspace, allowing other AI agents (like Claude Code) to read, write, patch and run commands in a Docker-isolated directory. It serves five sandbox tools and nothing else; it does not proxy model calls.

The server listens on 127.0.0.1 by default. Binding any other address (`--host 0.0.0.0`) requires a bearer token of at least 32 bytes; generate it with a cryptographically secure random source and pass it in `OPERATOR_HARNESS_MCP_TOKEN` rather than `--token`, because command lines are visible to other local users. MCP serves plain HTTP, so expose a non-loopback server only over an encrypted private network (such as Tailscale) or through a TLS-terminating proxy. Requests with a browser `Origin` header (unless allowed with `--allow-origin`) or a non-JSON content type are refused, so a web page cannot drive the server.

## Start the server

`--sandbox-workspace` is required; `mcp-serve` exits with an error without it.

```bash
export OPERATOR_HARNESS_MCP_TOKEN=$(python3 -c "import secrets; print(secrets.token_hex(32))")
operator-harness mcp-serve --sandbox-workspace /opt/operator/sandbox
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

See [Deploying MCP server on a homelab](#deploying-mcp-server-on-a-homelab) for a full walkthrough.

## Tools exposed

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
- **Browser guard**: foreign `Origin`, non-JSON `Content-Type` and (tokenless loopback) foreign `Host` headers are refused, which blocks cross-site requests and DNS rebinding
- **Per-client rate limiting** (token bucket, keyed by client)
- **Bounded HTTP requests** (64 active at once; 30-second body deadline; overflow or stalled uploads are rejected)
- **Sandbox serialization**: asyncio.Lock prevents interleaved writes and race conditions
- **Workspace safety**: symlink rejection; roots, system folders and your home folder (or anything above it) are refused as workspaces

## Server options

```
--port              Server port (default: 8741)
--host              Bind address (default: 127.0.0.1; anything else needs a token)
--token             Bearer token (env: OPERATOR_HARNESS_MCP_TOKEN, preferred)
--allow-origin      Browser origin allowed to call the server (repeatable)
--rate-limit        Requests per second limit (default: 10)
--sandbox-workspace Workspace directory served by the sandbox tools (required)
--sandbox-image     Docker image for sandbox (default: python:3.11-slim)
--sandbox-network   Docker network for sandbox (default: none)
--sandbox-memory    Memory limit for sandbox (default: 512m)
--sandbox-cpus      CPU limit for sandbox (default: 1)
--allow-sensitive   Allow sandbox file tools to access sensitive files (.env, *.pem, etc.)
--redact-artifacts  Scrub credentials from sandbox command output
```

## Operating notes

### Using the tools

Use `sandbox_read`, `sandbox_write`, and related tools for workspace operations. `sandbox_exec` runs commands in Docker with the command classifier. Allowlisted commands run; dangerous, unknown, and hard-denied commands return `POLICY_DENIED`. MCP has no confirmation channel, so use an interactive Operator session for commands that need approval.

The container can read every file in its mounted workspace. Keep credentials outside that directory; the file-tool denylist does not constrain code run with `sandbox_exec`.

If an execution worker fails unexpectedly or returns an invalid result, the sandbox
blocks further commands and workspace access because cleanup cannot be confirmed.
Before restarting the server, verify that any affected command and container have
stopped. If container removal is the only unconfirmed cleanup, a workspace
request can retry it and resume access once removal is confirmed.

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
git clone https://github.com/cainky/operator-harness ~/operator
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
