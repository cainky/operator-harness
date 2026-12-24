# Checks, tiers and isolated runs

You supply the acceptance command, the model cannot declare itself done, and the result comes back as a patch you review.

## Isolated runs

```bash
operator-harness run "fix the failing tests" --tier isolated \
  --docker-image my-test-image --check "python -m pytest -q"
```

- **Copy.** `--workspace` (default: the current folder) is copied to a disposable folder. Commands run there in Docker containers without a network. The original is not mounted.
- **Left out of the copy:** root `.git` and `.runs`, tool caches (`__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`) and installed dependencies (`node_modules`, and `.venv` or `venv` with a `pyvenv.cfg`). They are also left out of the checks, the patch and the baseline, so you can run your own tests before applying.
- **Refused:** links, hard-linked files, nested `.git`, special files, more than 100,000 entries or 1 GiB.
- **Checks.** Each check round runs on a fresh read-only snapshot. The snapshot that passes is exactly what the patch contains. Checks that write into the project need to write to `/tmp` instead.
- **Approvals.** Steps in the copy are approved automatically; dangerous commands still ask, and are refused when nobody can answer. The patch is what you approve. `--mode safe` asks about every step.
- **Output.** The patch goes to `--patch-out`, or beside the workspace. It must be a new file outside the workspace. Logs go in `.operator-runs` next to it. No patch is written unless the checks pass.

The image must contain the project's test tools and dependencies. Nothing installed during a run is kept between commands. A check program, or a `python -m` module, that the image lacks is reported before the model starts.

### Node projects

Install dependencies at `/node_modules` in the image. Node and npm search upwards from the project at `/workspace`, so `npm test`, `require` and `import` find them there. A run notes when the image has none. For a single package:

```dockerfile
FROM node:22-slim
COPY package*.json /
RUN npm ci --prefix /
```

For npm workspaces with their packages in `packages/`, link that folder to the copy so the tests use the edited packages:

```dockerfile
FROM node:22-slim
COPY . /deps
RUN cd /deps && npm ci && mv node_modules / && ln -s /workspace/packages /packages
```

Rebuild the image when the dependencies change. pnpm and Yarn layouts are untested.

### What a check proves

A passing check is not proof against a malicious model, which can change the tests too. Review the patch. Docker is not a boundary against every kernel or daemon vulnerability.

## Applying the patch

```bash
operator-harness apply-isolated-patch ../result.patch --workspace ./project
```

This refuses a project that changed since the run started, then writes the checked bytes exactly, whatever the project's Git attributes say about line endings. It does not touch the Git index. Apply on the same kind of operating system as the run, and do not edit the project while it runs. Plain `git apply` works too but skips the baseline check.

What a Git patch cannot carry:

- Adding or removing empty folders. The run fails instead of publishing.
- On POSIX, permissions other than 644 and 755 on files that change. New files and folders get standard permissions, whatever the umask.
- Ownership, ACLs and extended attributes. These are lost silently.

Once writing the patch has started, cancelling waits for it to finish; check the output path before retrying.

## Checks

`--check` (repeatable) runs after the model calls `finish`. If one fails, the model gets the output and keeps working, up to `--check-rounds` times (default 3). After that the run ends `check_failed` (exit code 8). A check that cannot run counts as a failure.

Checks are split into arguments without a shell: Windows quoting for native runs on Windows, POSIX quoting otherwise. Their arguments are never logged or sent to the model, because they may hold credentials; reports number them instead. Their output is logged and shown to the model, so do not print secrets, or use `--redact-artifacts`. `run_end` records the last outcome as `passed`, `failed`, `not_run` or `interrupted`.

## Tiers

| Tier | Works on | Runner | `--check` | Approvals |
|---|---|---|---|---|
| none given | your files | any (default native) | optional | `normal` |
| `trusted` | your files | any (default native) | optional | `normal` |
| `standard` | your files | any (default native) | required | `safe` |
| `contained` | your files, mounted in Docker | Docker, no network | required | `safe` |
| `isolated` | a copy | Docker, no network | required | automatic |

A combination a tier cannot satisfy is an error, never a silent downgrade. `contained` and `isolated` need a non-root container with a read-only root, and fail when Docker is unavailable.

`--continue` is not supported: the log does not hold the full conversation. Start a new run and put the context in the task.
