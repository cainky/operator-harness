# Run logs

Each run has a folder, `.operator-runs/<run_id>/` beside the patch or `.runs/<run_id>/` in the workspace:

- `run.jsonl`: one JSON event per line
- `config.json`: the settings of the run
- `artifacts/`: reserved, currently empty

`report`, `explain`, `replay` and `list` read `./.runs` unless you pass `--runs-dir`.

```bash
jq 'select(.event == "tool_call")' run.jsonl
jq 'select(.event == "tool_result") | {tool, duration_ms}' run.jsonl
jq -r 'select(.event == "run_end") | .final_message' run.jsonl
```

Command output is shown to the model but not logged, except for the output of a failed check. Check arguments are never logged.

## Checking that a log was not changed

Every line extends a SHA-256 chain. When a run ends, its final value (the chain head) is printed and saved outside the workspace:

```
run 20261210_143022_a1b2c3d4 log chain head 9f2c...e1 (anchor: ...)
```

```bash
operator-harness replay <run_id> --verify --strict
operator-harness replay <run_id> --verify --expect-head 9f2c...e1
```

Any edited, removed, added or reordered line fails, including changes the model made during the run. If there is nothing to compare with, the result says that integrity was not verified, and `--strict` fails.

**Which copy to trust.** Saved values are in `%LOCALAPPDATA%\operator-harness\anchors` on Windows and `~/.local/state/operator-harness/anchors` elsewhere, or in `OPERATOR_HARNESS_ANCHOR_DIR`. With the native or WSL runner, a command could rewrite them, so compare with the printed value. With Docker they are out of reach.

**Limits.** Verification refuses logs over 64 MiB or 20,000 lines, and lines over 8 MiB.
