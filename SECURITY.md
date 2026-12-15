# Security Posture

Operator is designed for **local developer workflows** with strong guardrails, not as a hardened multi-tenant sandbox.

## Threat model

### What Operator defends against

- **Path traversal**: Accidental or model-driven edits outside the workspace via directory traversal, symlinks, junctions, UNC paths, drive letters, or ADS
- **Dangerous commands**: Shell command execution gated by policy engine with allowlist/denylist classification
- **Sensitive file access**: Built-in denylist blocks reads/writes to credential files (`.env`, `id_rsa`, `.git/config`, etc.), extensible via `.operatorignore`
- **Credential leakage**: `--redact-artifacts` scrubs secrets from command output before it is logged and before the model sees it
- **Runaway execution**: Infinite loops and unbounded tool usage via budgets and loop detection
- **Resource exhaustion**: Tool output capture is capped at 1 MB per stream; provider response bodies are capped at 1 MiB while streaming
- **Non-interactive failures**: Prompts cannot block in non-interactive (`--json` / `--ci`) runs; every prompt becomes a denial

### Defense mechanisms

| Threat | Mitigation |
|--------|-----------|
| `../` traversal | Rejected at path validation |
| Symlink/junction escape | Reparse point detection on Windows |
| UNC paths (`\\server\share`) | Blocked by prefix pattern |
| Drive letters (`C:\`) | Blocked by colon detection |
| ADS (`file:stream`) | Blocked by colon detection |
| Sensitive file access | Built-in denylist + `.operatorignore` |
| Credential in stdout | `--redact-artifacts` pattern scrubbing (before logging and before the model sees it) |
| Dangerous commands | Policy classification + prompt/deny |
| Process hangs | Timeout + graceful/force kill cascade |
| Kill-resistant processes | KILL_FAILED detection stops run |
| Malformed tool JSON | Parse error preserved, retry requested |
| Output flooding | Ring buffer caps at 1MB per stream |
| Oversized provider response | 1 MiB decoded-body cap enforced while streaming |
| Container escape | Docker: `--cap-drop ALL`, `--no-new-privileges`, `--read-only`, `--network none` |

## Workspace roots

`run --workspace` and `mcp-serve --sandbox-workspace` refuse a filesystem root, a system folder, your home folder, and any folder that contains your home folder. The denylist below guards the harness's file tools only: with the Docker runner or the MCP sandbox, the whole workspace is mounted into the container, and commands there can read every file in it. Docker execution refuses a workspace containing a regular file hard-linked outside that workspace, because the read-write bind mount would otherwise expose and mutate the outside inode. Internal hard links are allowed. The preflight scans at most 250,000 filesystem entries and refuses larger workspaces so an untrusted tree cannot make the guard consume unbounded host resources. External hard links are common in virtual environments and dependency caches; move those outside the workspace or use copied files. Keep secrets outside the workspace. Point the workspace at a project folder.

On Windows the path jail also refuses device names in any path component (`CON`, `NUL`, `AUX`, `PRN`, `COM0`-`COM9`, `LPT0`-`LPT9`, `CONIN$`, `CONOUT$`, also with an extension such as `nul.txt`): opening one reaches the device, not a file, so a write would report success while the data went nowhere (or to a port).

## Sensitive path protection

Operator includes a built-in denylist of sensitive file patterns that are blocked by default, regardless of policy mode:

- `.env`, `.env.*` (environment files)
- `id_rsa*`, `id_ed25519*`, `id_ecdsa*`, `id_dsa*` (SSH keys)
- `*.pem`, `*.key`, `*.pfx`, `*.p12` (certificates and private keys)
- `.git/config`, `.git/credentials`, `.git/hooks/**` (git secrets and hooks)
- `.netrc`, `.pgpass`, `.my.cnf`, `.npmrc`, `.pypirc` (tool credentials)
- `credentials.json`, `service-account*.json` (cloud credentials)
- `.aws/credentials`, `.docker/config.json`, `kubeconfig`, `.kube/config` (service configs)
- `.envrc`, `.env/**`, `.git-credentials`, `_netrc`, `.git/modules/**/config`, `.ssh/**`, `.aws/**`, `.gnupg/**`, `.azure/**`, `.config/gcloud/**`, `.config/gh/hosts.yml`, `.gem/credentials`, `.dockercfg`, `.vault-token`, `.htpasswd`, `.boto` (more credential stores)
- `*.keystore`, `*.jks`, `*.kdbx`, `*.tfstate`, `*.tfvars`, `.terraform/**`, `secrets.{yml,yaml,json,toml}`, `client_secret*.json`, `application_default_credentials.json`, `secring.gpg`
- `.runs`, `.runs/**` (the harness's own run logs, so the model cannot rewrite its audit trail through file tools)
- `.operatorignore` (the deny rules themselves)

### `.operatorignore`

Place a `.operatorignore` file in the workspace root to extend the denylist with additional patterns. Uses gitignore syntax:

Ignore files are bounded to 1 MiB, 4,096 patterns, and 4,096 characters per pattern. An oversized file is rejected instead of being partially loaded.

```
# Block all config directories
config/secrets/
*.secret
internal/keys/**
```

The `--allow-sensitive` flag overrides the denylist for cases where the agent legitimately needs access (e.g., modifying `.env.example`).

## Artifact redaction

When `--redact-artifacts` is enabled, Operator scrubs recognized credential patterns from command output (stdout/stderr) before it is logged and before the model sees it:

| Pattern | Example |
|---------|---------|
| AWS access keys | `AKIA...` |
| AWS secret keys | 40-char base64 after `aws_secret_access_key` |
| GCP service account keys | `"private_key": "-----BEGIN..."` |
| GitHub tokens | `ghp_...`, `gho_...`, `github_pat_...` |
| Generic API keys | `sk-...`, `api_key=...` |
| JWTs | `eyJ...` (3-segment base64) |
| PEM private keys | `-----BEGIN RSA PRIVATE KEY-----` |
| Connection strings | `postgresql://user:pass@host`, `mongodb://...` |
| Bearer tokens | `Authorization: Bearer ...` |
| PGP private key blocks | `-----BEGIN PGP PRIVATE KEY BLOCK-----` (with `Version:`/`Comment:` armor headers) |
| URL credentials | `https://user:pass@host` (any scheme; only `user:pass` is replaced) |
| Vendor tokens | Stripe `sk_live_`/`rk_live_`, npm `npm_`, GitLab `glpat-`, Hugging Face `hf_`, SendGrid `SG.` |
| Other auth headers | `Authorization: Basic/token/Digest ...`, Azure `AccountKey=` / `SharedAccessKey=` |
| Named secrets | `PASSWORD=`, `client_secret:`, `AUTH_TOKEN=` (12+ chars; names ending in password, secret, access_token, auth_token, refresh_token, private_key) |

Redaction is applied in memory before the output is written to the run log or returned to the model. Nothing is written to `artifacts/` today.

Partial PEM blocks (truncated output containing `-----BEGIN` without `-----END`) trigger a `PEM_PARTIAL` warning. Binary output (null bytes detected) triggers a `BINARY_LIKE_OUTPUT` warning.

## Supported execution configurations

| Configuration | Intended use | Security guarantees | Status |
|---|---|---|---|
| NativeRunner | Local development | Path jail, policy engine only. **No OS-level isolation.** | Supported (dev only) |
| WSLRunner | Windows local dev | Same as NativeRunner, executed via WSL. | Supported |
| DockerRunner | CI, sandboxing, untrusted code | Network isolation, read-only root, dropped caps, resource limits. | **Recommended** |
| `--ci` preset | CI pipelines | DockerRunner + Safe mode + strict budgets. | **Recommended** |
| MCP Chat Runtime | Claude Code chat only | No filesystem or command access. | Supported |
| MCP Sandbox Tools | Claude Code execution | Docker isolation, path jail, and non-interactive command policy. | Supported |

**Operator does not guarantee host safety when executing untrusted code outside the Docker runner.**

## What Operator does NOT guarantee

### No kernel-level sandbox on Windows NativeRunner

On Windows NativeRunner, Operator does **not** provide OS-level isolation. It enforces:

- Workspace path jail for file operations
- Command policy checks for `run_cmd`
- Budgets and kill switches

A malicious or compromised program executed via `run_cmd` could still attempt harmful actions within the user's OS permissions. For stronger isolation, use:

- **Docker runner** (`--runner docker`) for container-level isolation
- **Safe mode** for untrusted tasks
- **`--ci`** preset for combined Docker + safe mode + tight budgets
- Hard-deny policies for sensitive commands

### TOCTOU limitations

Operator validates paths before operations and anchors file access to opened directory handles:

- POSIX traversal uses no-follow directory descriptors and descriptor-relative reads, writes, listings, and deletes.
- Windows opens each component relative to its parent handle, rejects reparse points, and performs reads, atomic replacements, listings, and deletes relative to those handles. Open directory handles deny delete sharing so Windows cannot rename a traversed component during the operation.
- Writes remain atomic, and reads accept only regular files and enforce size limits on the open handle.
- Reads reject files with more than one hard link, using the opened file's link count. A hard link can make an outside secret appear under an ordinary in-workspace name, so path-based sensitive checks alone cannot classify it.

Race-injection tests replace an intermediate directory, the workspace root, or a workspace ancestor with an outside symlink/junction. Host file tools reject the swap without reading or changing the outside sentinel; handle-relative operations also remain anchored after opening. On POSIX, a same-user process that can rename an opened directory outside the workspace can move the directory object itself. This path jail is not an isolation boundary against arbitrary same-user filesystem actions. Native and WSL commands run with the host user's permissions. Docker mounts the validated canonical workspace path and destroys its container after each command; a same-user process that can replace that canonical path before the daemon opens it remains outside the guarantee. MCP sandbox operations share a lock, which prevents races through that MCP instance but does not constrain other same-user processes.

### Network isolation

NativeRunner and WSLRunner do not block network access. Commands can make outbound connections. Sensitive operations like `curl`, `ssh`, and `git push` are classified as dangerous and require prompting in Normal mode, and still prompt in YOLO mode (denied when the run is non-interactive).

The Docker runner defaults to `--network none`, which blocks all network access from within the container. This can be overridden with `--docker-network` if network access is needed.

MCP `sandbox_exec` applies the command classifier in non-interactive Normal mode before starting a container. Allowlisted commands run; dangerous, unknown, and hard-denied commands return `POLICY_DENIED` because MCP cannot ask for confirmation. This command-level policy is not a destination allowlist or a substitute for Docker isolation. An allowlisted interpreter can still run project code, so keep the default Docker network disabled for untrusted work.

Chat token usage reported by providers is untrusted. The runtime floors reported counts at local size estimates and falls back to estimates for malformed values, so zero or negative usage cannot bypass session and provider budgets.

## Payments (`--max-spend-usd`)

`x402_pay` is exposed only when `--max-spend-usd` is set. Today the wallet is a mock ledger: no keys, no network, no real money.

- **Host-side network access.** A real wallet makes HTTP requests from the host process, outside any container network namespace. `--max-spend-usd` with `--runner docker --docker-network none` is therefore refused unless you pass `--allow-host-payments`.
- **SSRF guard.** Literal private/loopback/link-local IPs and `localhost`/`.local`/`.internal` names are always refused. For wallets that make real requests, the hostname is resolved first and refused if any answer is private or if it does not resolve.
- **Keys.** The engine never holds keys. A real signer must run as a separate process (ideally under a separate OS user) and enforce its own cap independently.
- **Quote pinning.** `authorize_and_pay` takes the approved quote; a signer must refuse if the seller's challenge changes (price above quote, different `pay_to`) after the quote.
- **Verdicts come from the wallet backend, never the model.** `do_not_pay` is a hard deny in every mode, including YOLO.
- **Logging.** URLs are logged without query strings, fragments or userinfo, in both `tool_call` and `spend` events.
- **Exact arithmetic.** Money is handled as integer micro-USD.
- **Paycheck transport limits.** Requests have one deadline across stdin writes and response reads. Backend output is capped at 1 MB per line, 32 queued lines and 128 levels of JSON nesting; excessive output fails closed. The backend process tree is stopped on failure or close (with the process-group escape limitations described for native execution).
- **Quotes are checked too.** A quote with a verdict outside ok/caution/do_not_pay, a price that is not a finite non-negative number, a malformed network or recipient, or a URL other than the one that passed the SSRF guard (for example after a redirect) becomes `do_not_pay` and is logged for the requested URL.
- **Signer reports are not trusted blindly.** A settlement report with an unknown status, or a settled amount that is not a finite, non-negative number, is logged as `mismatch` and charged at the quoted price. The budget never grows back from a reported refund, and a spend event is always written. Only `failed` and `not_attempted` count as nothing spent.

## Known limitations

Found in review and deliberately left as documented limits rather than hidden:

- **The run log is tamper-evident, not tamper-proof.** A hash chain shows that a log was changed; it cannot stop the change or restore the original. With the native or WSL runner a model command can also rewrite saved anchors of earlier runs (same OS user), so compare against the chain head printed at the end of the run when it matters.
- **The command classifier is a speed bump, not a boundary.** Allowlisted interpreters (`python script.py`, `node app.js`, `npm run`, `cargo run`) run whatever code the model wrote into the workspace. Classification catches inline-code flags, shells, force pushes and similar, but only a container (`--runner docker`) contains what a command does.
- **WSLRunner has no jail inside WSL.** Commands get a scrubbed environment but can reach `/mnt/c/...`. Treat it like NativeRunner.
- **Redaction is per output chunk.** A secret split across two separate command outputs is not reassembled.
- **Loop detection** catches the same step three times in a row and a 2-step cycle (A B A B A B) repeated three times, with identical arguments. Longer cycles are stopped by the failure and step budgets instead.
- **Wall-time budget** is checked between steps, and each command's timeout is capped at the time left in the run, so a single command cannot carry the run past `--timeout`.
- **`ask_model` without a `session_id`** starts a fresh session each call, so per-session budgets do not limit it; the per-provider cap does.

## Docker runner security defaults

When using `--runner docker` or `--ci`, commands execute inside ephemeral containers with these defaults. You can raise the CPU, memory, and PID limits with `--docker-cpus`, `--docker-mem`, and `--docker-pids`. The MCP sandbox defaults to `512m` / 1 CPU / 256 PIDs.

| Setting | Value | Purpose |
|---------|-------|---------|
| `--network` | `none` | No network access |
| `--cap-drop` | `ALL` | Drop all Linux capabilities |
| `--security-opt` | `no-new-privileges` | Prevent privilege escalation |
| `--read-only` | (root fs) | Root filesystem is read-only |
| `--cpus` | `2` | Limit CPU consumption |
| `--memory` | `2g` | Limit container memory |
| `--pids-limit` | `512` | Bound process and thread creation |

The workspace is bind-mounted read-write at `/workspace`, with no disk quota; a command can still fill the host filesystem through workspace writes. A fresh container runs each command and is destroyed immediately afterward, including after timeout. Workspace files persist through the bind mount; container-local files, installed tools and background processes do not persist between commands.

## Policies and modes

| Mode | Intended use | Mutations | Commands | Dangerous |
|------|--------------|-----------|----------|-----------|
| **Safe** | Untrusted repos | Prompt/deny | Prompt/deny | Prompt/deny |
| **Normal** | Day-to-day work | Allow | Allow (allowlisted) | Prompt |
| **YOLO** | Trusted automation | Allow | Allow | Prompt (denied when non-interactive) |

### Approval prompts

A prompt shows exactly what will happen: the full command (every argument, quoted) and its working directory, the path for writes, patches and deletes, the content or patch text (content longer than 2,000 characters is cut, and the prompt says how much is not shown), and the amount, network, recipient, URL and findings for payments. Every model-chosen value is printed as plain text, never as terminal markup, and control or invisible characters (escape sequences, carriage returns, newlines inside an argument, bidirectional overrides, zero-width characters) are shown as visible escapes such as `\x1b` or `\u202e`, so a model cannot hide or redraw part of a prompt.

### Hard-deny list

Some executables are **always blocked** regardless of mode (`HARD_DENY_EXECUTABLES` in `operator_core/policy/classifier.py`):

- `format`, `diskpart`, `bcdedit`
- `fdisk`, `mkfs*`, `dd`, `parted`, `wipefs`
- `shutdown`, `reboot`, `halt`, `poweroff`
- `sudo`, `su`, `doas`, `runas`

Commands started by a launcher (`uv run`, `uv tool run`, `uvx`, `npx`, `npm exec`/`npm x`) are classified as well, and the stricter result wins: `uv run pytest` stays allowlisted, `uv run mytool` prompts like any unknown command, `uv run bash -c ...` and `npx -c "..."` are dangerous, and `uv run shutdown` is hard-denied.

Every check (hard-deny and dangerous alike) also applies to the command after a wrapper (`env`, `nohup`, `timeout`, `nice`, `xargs`, `find -exec`, `start`, `cmd /c`, `ionice`, `taskset`, `chrt`, `flock`, `chroot`, `strace`, `valgrind`, `firejail`, `runuser`, `sg`, `parallel`, and others); tools that take a whole command as one string (`watch`, `script -c`, `flock -c`, `sg -c`, `runuser -c`) count as shells and to Windows name variants (trailing dot or space, `.exe` suffix, `::$DATA`).

Batch files (`.bat`, `.cmd`, in any spelling Windows accepts) run through `cmd.exe`, which re-parses their arguments; Python does not escape them for it, so an argument like `x"&shutdown /s&"` would start a second command. Naming a batch file is classified dangerous (it always prompts, even in YOLO), and a batch file with any of ``& | < > ^ % ! "`` or a newline in a later argument is hard-denied. `npm` and `npx` on Windows run as `node npm-cli.js` / `node npx-cli.js`, so they never go through `cmd.exe`.

These checks read the command line. In YOLO mode an unknown program is allowed, and a program can do anything internally, so YOLO's guarantee is limited to what the command line itself names: a wrapper this list does not know, or a script, can still run a dangerous command. Use the Docker runner when that matters.

`rm -rf /` and the fork bomb are not hard-deny. They are classified dangerous: they always prompt, and are denied in non-interactive runs.

### Process handling

Every command runs windowless in a Windows Job Object (on Unix, in its own process group). No process outlives the command that started it: background processes are killed when the command returns or times out. The WSL runner passes a scrubbed environment (no `WSLENV` forwarding), so host tokens do not cross into Linux.

## Secrets and logging

Operator records run events and tool artifacts for reproducibility and debugging.

### What is logged

- Task descriptions
- Tool call names and argument summaries
- Tool results as one-line summaries (exit code, bytes written, error code and message). Command stdout/stderr is shown to the model but not written to disk
- Timing and token usage

### What is NOT logged

- Environment variable values (by default)
- Full message content (can be configured)
- Redacted credential patterns (when `--redact-artifacts` is enabled)

### Recommendations

- Use `--redact-artifacts` for runs that may encounter credentials in command output
- Avoid running commands that print secrets to stdout/stderr
- Use `.operatorignore` to block access to credential files
- Review run logs before sharing them
- Use Safe mode for repositories containing credentials
- Use Docker runner for untrusted codebases

## MCP server security

The MCP server (`operator-harness mcp-serve`) exposes chat completion and/or sandbox tools over HTTP. Security considerations:

### Authentication

- Binds 127.0.0.1 by default. `mcp-serve` refuses to start on any non-loopback address without a bearer token.
- Non-loopback binds reject tokens shorter than 32 bytes; length is only a floor, so generate the token cryptographically.
- The token comes from `OPERATOR_HARNESS_MCP_TOKEN` (preferred) or `--token`; a command-line token is visible to other local users in the process list.
- The MCP endpoint uses plain HTTP. Use loopback, an encrypted private network (such as Tailscale), or a TLS-terminating proxy; do not expose the bearer token over unencrypted networks.
- Without a token (loopback only), any local process can call the server, and the server prints a notice saying so.
- Tokens are compared in constant time with `hmac.compare_digest`.

### Model choice

`ask_model` accepts `provider` and `model` arguments, but the server answers only with the model given by `--model` and any listed with `--allow-model`; anything else is refused with `MODEL_NOT_ALLOWED` before a provider client is built. Without this, a client could pick a paid provider whose API key the server would read from its environment, or have the server send `--api-key` to another vendor.

### Browser requests

A web page can send a POST to a local server: a `text/plain` body needs no CORS preflight, and DNS rebinding lets a page reach 127.0.0.1 under its own domain name. Before auth, the server refuses:

- any request carrying an `Origin` header that is not allowed with `--allow-origin` (non-browser clients send none);
- any `Content-Type` other than `application/json`;
- when running without a token on loopback, any `Host` header other than `localhost`, `127.0.0.1` or `::1`.

### Rate limiting

- Bounded per-IP token bucket runs before browser/auth checks; authenticated calls also use an isolated shared token-prefix bucket
- Default: 10 req/s with burst of 20
- Stale client buckets evicted after 10 minutes of inactivity

### Request safety

- Content-Length validation: rejects malformed, negative, or oversized values
- Request body capped at 1MB
- Untrusted method and request ID fields are escaped and truncated in logs; unknown method/tool errors cap reflected names.
- Unexpected tool exceptions return and log only their type, without exception text or traceback. Denied commands log policy reasons and argument count, not command contents.
- JSON parse errors return proper JSON-RPC error codes, not 500s
- Non-finite numbers (including exponent overflow), unpaired Unicode surrogates, and invalid JSON-RPC envelopes are rejected before a tool runs. A malformed request ID cannot cause a write or model call followed by a response-serialization failure.

### Budget enforcement

- **Per-request**: byte cap on total message content (default 100KB)
- **Per-session**: token cap (default 500K) and turn cap (default 100)
- **Per-provider**: rolling token cap with planned-spend pre-check (rejects calls that would overshoot the cap)
- Budget checks happen **before** any session state mutation

### Session management

- Sessions bounded: max 200 (default), 24h TTL
- LRU eviction with deterministic tie-breaking prevents memory exhaustion
- Malicious clients creating many session IDs are bounded by max_sessions
- Session reset waits for active and queued chat requests before removing the session state.

### Sandbox isolation

When `--sandbox-workspace` is enabled:

- All file operations are path-jailed to the workspace root
- Symlinks are rejected before resolution (prevents escape)
- Dangerous root paths are rejected (platform-aware)
- Commands execute inside Docker with the same security defaults listed above
- All sandbox operations are serialized with `asyncio.Lock` (no interleaved writes)

## Reporting security issues

If you discover a security vulnerability, please report it via GitHub Issues or contact the maintainers directly. We take security seriously and will respond promptly.
