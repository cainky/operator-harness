# Done-checks, tiers and isolated runs

The core workflow: you supply the acceptance command, the model cannot declare itself done, and the result comes back as a patch you review.

## Done-checks

`--check "pytest -q"` (repeatable) makes the engine run your command after the model calls `finish`. If any check exits non-zero, the model gets the output back ("NOT DONE") and keeps working, up to `--check-rounds` times (default 3). If it still fails, the run ends `check_failed` (exit code 8), never `success`. Checks come from you, not the model, run through the selected runner (inside the container for docker), and a check that cannot run counts as a failure. Checks are split into arguments without a shell: Windows native runs use Windows quoting; Docker, WSL and native Unix runs use POSIX quoting. Reports identify checks by their order on the command line and omit their arguments. The run configuration records the runner, check count, retry limit, timeout, and relevant isolation and redaction settings without storing check arguments. Check output is still shared with the model and recorded in failure reports; avoid printing secrets, or enable `--redact-artifacts` for supported credential patterns. `run_end` records the latest check outcome: `passed`, `failed`, `not_run`, or `interrupted`.

## Tiers

`--tier` ties isolation, approval and checks together and errors on a combination it cannot satisfy. Standard, contained, and isolated use safe approval mode unless isolated explicitly uses `--yes` for yolo:

| Tier | Runner | yolo | `--check` |
|---|---|---|---|
| `trusted` | native, wsl, docker | no | optional |
| `standard` | native, wsl, docker | no | required |
| `contained` | docker only, `--docker-network none` | no | required |
| `isolated` | disposable copy; docker only, network off | yes | required |

## Isolated runs

`--tier isolated --workspace ./project --patch-out ../result.patch --check "python -m pytest -p no:cacheprovider" --yes` copies the project to a disposable workspace and runs commands in network-disabled Docker containers. Each check round uses a fresh candidate snapshot mounted read-only, and the successful snapshot supplies the Git binary patch. Review the patch before applying it. Run logs go in `.operator-runs` beside the patch. Git and Docker are required. The copy excludes root `.git` and `.runs`, rejects links and special files, and is limited to 100,000 entries and 1 GiB. Allow disk space for the baseline, candidate and check snapshot. An in-progress snapshot must finish before cancellation cleanup can remove it; an expired run does not start checks or patch publication. Checks that write into the workspace will need configuration to use `/tmp` instead.

## Applying the patch

After review, apply the patch with `operator-harness apply-isolated-patch ../result.patch --workspace ./project`. It rejects a workspace that differs from the run's baseline and preserves checked file bytes even when the project's Git attributes or configuration would convert line endings. Apply on the same operating system type used for the run. On POSIX, new files and directories use the checked standard permissions even if the caller's umask is stricter. Patches from runs with no file changes are accepted. The command does not update the project's Git index.

### Patch fidelity details

Each newly exported patch records a baseline fingerprint:
application rejects changes to workspace files, directories or POSIX modes since
the run began. Root `.git` and `.runs` are excluded. Apply on the same operating
system type used for the run. Nonempty patches exported before fingerprints were
introduced cannot be applied by this command; start a new isolated run instead.
Plain `git apply` ignores the fingerprint and does not perform this baseline check.
On POSIX, new files and directories use the checked standard permissions even
when the caller's umask is stricter.
Git patches cannot represent empty-directory additions or removals. Isolated runs
fail before publishing if their result requires such a change; add a file to the
directory or make the directory change separately after applying the patch.
On POSIX, export also rejects permission changes that Git cannot reproduce,
including custom file modes and directory mode changes. It also rejects content
changes to files with nonstandard modes, because Git cannot retain those modes
when applying the patch. Application also refuses an affected file whose mode
became nonstandard after export. Apply those changes separately.
Isolated workspaces reject hard-linked files; application also rejects a target
that acquired a hard link after export, since Git cannot preserve that link.
Keep the workspace stable while applying a patch: target checks and Git's writes
are separate operations and do not protect against concurrent changes.
Git patches do not carry ownership, ACLs, or extended attributes.

Once patch publication has started, cancellation waits for it to finish and the patch may still be written. Check the output path before retrying.

Choose a trusted `--docker-image` containing the project's test tools and dependencies; the default Python image does not include pytest. Containers do not retain installed packages between commands.

## Limits

When `--tier` is omitted, the default remains native/normal and checks are optional. YOLO requires `--tier isolated`, including when no tier was specified. Both Docker tiers require a read-only container root, non-root execution, and no host-side payments, and fail if Docker is unavailable. The `contained` tier still mounts the original workspace read-write. In `isolated`, the original is not mounted, but the candidate can modify its own tests or code; a passing check is not independent proof against a malicious candidate. Use trusted check commands and review the patch. Docker itself is not a security boundary against every kernel or daemon vulnerability. Chat and MCP model conversations do not run the agent's `finish` workflow and do not provide these checks.

`--continue` is unsupported: run logs do not contain the full conversation needed to resume. Start a new run and include any necessary context in its task.
