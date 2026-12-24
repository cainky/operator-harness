# User guide

Install and first run: [README](../README.md#set-up). This guide covers the recommended way to work, `--tier isolated`.

## What happens in a run

1. **Copy.** The project (`--workspace`, or the current folder) is copied to a temporary folder. `.git`, `node_modules`, virtual environments and tool caches such as `__pycache__` are left out, and so are credential files that Git does not track, such as `.env`.
2. **Work.** The model reads and edits the copy. Each command runs in a fresh Docker container without a network.
3. **Check.** When the model says it is finished, a snapshot is taken and each `--check` command runs on its own copy of it. If one fails, the model sees the output and continues, up to `--check-rounds` times (default 3).
4. **Patch.** The snapshot that passed becomes the patch, beside the project or at `--patch-out`. Files the checks wrote are not in it. If the checks never pass, there is no patch.

## Fixing a GitHub issue

```bash
operator-harness run --issue https://github.com/me/my-project/issues/12 --check "npm test" --docker-image my-test-image
operator-harness run "Start in src/cart.ts" --issue https://github.com/me/my-project/issues/12 --check "npm test"
```

Run it in your copy of the project. The model gets the title and text of the issue, marked as written by a stranger, and is asked to fix the bug and add a test for it. Your own advice goes in the task, as in the second line.

- `--issue` always runs with `--tier isolated` and refuses `--allow-sensitive`.
- Comments on the issue are not read, and neither are links or pictures. HTML comments and invisible characters are removed, because you would not see them on the page. Only the first 12,000 characters are used.
- Your existing tests may pass with the bug still there. So at the end the checks also run on your old code with only the patch's tests added, and the result says `Proof` if they fail there, or `WARNING` if they pass. Tests are recognised by their usual names, such as `tests/` or `cart.test.ts`. Still read the test: it has to fail because of this bug.
- A bug that needs the internet to show up cannot be reproduced.
- For a private project, or when GitHub's limit for anonymous requests is reached, set `GITHUB_TOKEN`. It is only sent to GitHub, never to the model.

## Choosing a check

```bash
--check "python -m pytest -q"
--check "npm test"
--check "ruff check --no-cache ." --check "python -m pytest -q"   # all must pass
```

- Try the check in the image yourself first. If it fails for another reason, such as a missing dependency, the model goes in circles.
- Use `python -m pytest`. Plain `pytest` may not find your project's modules.
- Every check starts from a clean copy. If one step needs the output of another, put both in one script.
- The model sees a check's output but not its command. If it needs the command, put it in the task.
- There is no shell, so `&&` and `|` do not work. Use several `--check` options or a script.

## Building the image

The image provides everything the project needs to run. Rebuild it when dependencies change. The README has the short versions for Python and Node.

Node looks for packages in `/node_modules`, so install them there. For pnpm (Yarn 1 works the same way, with `yarn.lock`), the `PATH` line makes `pnpm test` find your tools:

```dockerfile
FROM node:22-slim
COPY package.json pnpm-lock.yaml /
RUN npm install -g pnpm@9 && cd / && pnpm install --frozen-lockfile
ENV PATH=/node_modules/.bin:$PATH
```

For npm workspaces with packages in `packages/`:

```dockerfile
FROM node:22-slim
COPY . /deps
RUN cd /deps && npm ci && mv node_modules / && ln -s /workspace/packages /packages
```

Yarn 2 and later, and pnpm workspaces, are untested.

## Applying the patch

```bash
operator-harness apply-isolated-patch ../fix.patch --workspace ./my-project
```

This refuses to run if the project changed since the run started. Running your own tests in between is fine. Apply it on the same kind of operating system as the run.

A Git patch cannot carry everything. A run fails without a patch if the result adds or removes an empty folder, or on Linux and macOS changes permissions other than the executable bit. `apply-isolated-patch` keeps the permissions your files have. Ownership and extended attributes are not carried over.

Projects with symbolic links, hard links, nested Git repositories, more than 100,000 files and folders or more than 1 GiB are refused. The folders left out of the copy do not count.

## Approvals

| Mode | Edit files | Delete files | Run commands | Dangerous commands |
|---|---|---|---|---|
| `yolo`, the default with `--tier isolated` | yes | yes | yes | ask |
| `normal`, the default otherwise | yes | ask | known safe ones; otherwise ask | ask |
| `safe` | ask | ask | ask | ask |

If nobody can answer (`--json`, `--ci` or no terminal), "ask" means no. A few commands, such as `sudo` and `shutdown`, are always refused. `yolo` only works with `--tier isolated`. Choose another mode with `--mode`.

## Tiers

| `--tier` | Works on | Runs commands in | `--check` | Default mode |
|---|---|---|---|---|
| `isolated` | a copy | Docker, no network | required | `yolo` |
| `contained` | your files | Docker, no network | required | `safe` |
| `standard` | your files | your machine | required | `safe` |
| `trusted`, or none | your files | your machine | optional | `normal` |

`standard` and `trusted` also accept `--runner docker` or `--runner wsl` ([runners](runners.md)). A tier never falls back to something weaker: if Docker is missing, the run fails.

## CI and scripts

```bash
if operator-harness run "fix the failing tests" --ci --tier isolated \
     --docker-image my-test-image --check "python -m pytest -q" \
     --patch-out ../fix.patch > run.jsonl 2> run.log
then echo "patch ready: ../fix.patch"
else cat run.log
fi
```

`--ci` prints events as JSON lines and lowers the limits to 20 steps and 5 minutes. Always combine it with `--tier isolated`: on its own it uses `safe` mode, so the model can only read.

Use `run -` to read the task from standard input.

| Exit code | Meaning |
|---|---|
| 0 | Success: the checks passed and the patch was written |
| 1 | Error |
| 2 | The model needs an answer; put it in the task and start again |
| 3 | The model repeated itself |
| 4 | A limit was reached (steps, time, tool calls or failures) |
| 5 | You stopped it at an approval prompt |
| 6 | The model kept answering without a valid tool call |
| 7 | The model gave up |
| 8 | The checks kept failing |

## Limits

| Option | Default |
|---|---|
| `--max-steps` | 50 |
| `--timeout` | 600 seconds |
| `--check-rounds` | 3 |
| `--context-tokens` | 16000 (an estimate; raise it for larger models) |
| `--output-tokens` | 4096 |
| `--docker-cpus`, `--docker-mem`, `--docker-pids` | 2, 2g, 512 |

A run also stops after 100 tool calls, 5 failures in a row or 20 in total.

## Looking at a run

Logs of isolated runs are in `.operator-runs`, beside the patch. Other runs log to `.runs` in the workspace, which is where these commands look by default:

```bash
operator-harness report <run_id> --runs-dir ../.operator-runs
operator-harness explain <run_id> --runs-dir ../.operator-runs
```

## When something goes wrong

| Problem | What to do |
|---|---|
| Anything about Docker, Ollama or the model | `operator-harness doctor --verbose` |
| "not in the Docker image" | Add your test tool to the image |
| Checks keep failing, but the change looks right | Run the check in the image yourself; it may be the check |
| The model loops or gives up | Make the task more specific, or use a stronger model |
| Time runs out | Raise `--timeout`. A model without a GPU can need 30 minutes |
| The model answers without calling tools | `provider-validate --provider ollama --model <name>` shows whether it can |
| `KILL_FAILED` | A process may still be running. Check for it before you start again |

There is no way to resume a run. Start a new one and put what matters in the task.
