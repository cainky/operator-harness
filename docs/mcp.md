# MCP server

Optional. It gives another agent, such as Claude Code, five tools that work in one folder, with commands running in Docker. It does not run tasks, checks or patches; for those use `operator-harness run`.

## Start it

```bash
uv tool install ".[mcp]"   # from the checkout
export OPERATOR_HARNESS_MCP_TOKEN=$(python3 -c "import secrets; print(secrets.token_hex(32))")
operator-harness mcp-serve --sandbox-workspace ~/sandbox
```

Connect Claude Code:

```bash
claude mcp add --transport http operator-sandbox http://127.0.0.1:8741/mcp \
  --header "Authorization: Bearer $OPERATOR_HARNESS_MCP_TOKEN"
```

## Tools

| Tool | What it does |
|---|---|
| `sandbox_exec` | Run a command in Docker, up to 300 seconds. Only known safe commands run, because nobody can approve others |
| `sandbox_read` | Read a text file, up to 512 KiB |
| `sandbox_write` | Write a text file, up to 500 KiB |
| `sandbox_list` | List a folder, up to 500 entries |
| `sandbox_patch` | Replace text that occurs exactly once |

The file tools refuse `.env`, keys and similar files, but commands can read everything in the folder. Keep credentials out of it.

Cancelling does not undo a write that has started. If the server cannot confirm that a command stopped, it blocks the workspace; check for leftover containers before you restart it.

## Options

| Option | Default |
|---|---|
| `--sandbox-workspace` | required |
| `--host`, `--port` | `127.0.0.1`, `8741` |
| `--sandbox-image` | `python:3.11-slim` |
| `--sandbox-network` | `none` |
| `--sandbox-memory`, `--sandbox-cpus` | `512m`, `1` |
| `--rate-limit` | 10 requests per second |
| `--allow-origin` | none; browser origins that may call the server |
| `--allow-sensitive`, `--redact-artifacts` | off |

## Reaching it from another machine

Any address other than loopback needs a token of at least 32 bytes. The server speaks plain HTTP, so use a private encrypted network such as Tailscale, or a proxy with TLS.

On a Linux server with Docker and uv, from a checkout in `~/operator`:

```bash
uv sync --all-extras
docker pull python:3.11-slim
mkdir -p ~/operator-sandbox
printf 'OPERATOR_HARNESS_MCP_TOKEN=%s\n' "$(python3 -c 'import secrets; print(secrets.token_hex(32))')" \
  | sudo tee /etc/operator-mcp.env >/dev/null
sudo chmod 600 /etc/operator-mcp.env
```

`/etc/systemd/system/operator-mcp.service`:

```ini
[Unit]
Description=operator-harness MCP server
After=network.target docker.service
Requires=docker.service

[Service]
User=your-user
WorkingDirectory=/home/your-user/operator
EnvironmentFile=/etc/operator-mcp.env
Environment=PATH=/home/your-user/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/home/your-user/.local/bin/uv run operator-harness mcp-serve --sandbox-workspace /home/your-user/operator-sandbox --host 0.0.0.0
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now operator-mcp
sudo cat /etc/operator-mcp.env   # the token for the client
```

Then use the `claude mcp add` command above with the server's address. How the server protects itself is in [SECURITY.md](../SECURITY.md#mcp-server).
