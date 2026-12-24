# Run logs

Each run writes a structured event log to `<workspace>/.runs/<run_id>/`, or for isolated runs to `.operator-runs/<run_id>/` beside the patch:

```
.runs/<run_id>/
  run.jsonl          # Event stream
  config.json        # Frozen run config
  artifacts/         # Created empty; nothing is written here yet
```

`replay`, `list`, `report` and `explain` read `./.runs` by default; pass `--runs-dir` to point elsewhere.

Use `operator-harness replay` for a human-friendly view, `operator-harness report` for a structured summary.

## Tamper-evident log

Every event line extends a SHA-256 hash chain that the harness keeps in memory as it writes. At the end of a run it prints the chain head to stderr and saves it as an anchor outside the workspace (`%LOCALAPPDATA%\operator-harness\anchors` on Windows, `~/.local/state/operator-harness/anchors` elsewhere; override with `OPERATOR_HARNESS_ANCHOR_DIR`):

```
run 20261210_143022_a1b2c3 log chain head 9f2c...e1 (anchor: ...)
```

`replay --verify` recomputes the chain and compares it with the anchor, or with the head you kept (`--expect-head 9f2c...e1`). It parses and hashes the same bounded byte stream, so concurrent log replacement cannot combine one file's structural checks with another file's anchor. Any edited, deleted, reordered or added line, including a model command rewriting `run.jsonl` during the run, makes it fail. If there is neither an anchor nor `--expect-head`, verify says integrity was NOT verified (and `--strict` fails), so deleting the anchor never makes a modified log look clean. With the native or WSL runner the default anchor directory belongs to the same OS user as model commands, so the printed head (your terminal or CI log) is the copy to trust; with `--runner docker` the default anchor directory is out of reach too. Keep any `OPERATOR_HARNESS_ANCHOR_DIR` override outside the mounted workspace.

Verification caps an individual line at 8 MiB, the full log at 64 MiB, a run at 20,000 physical lines, JSON at 20,000 structural characters and 128 nested containers per event/anchor, each artifact hash at 16 MiB, all artifact hashing for a run at 64 MiB, and anchor files at 64 KiB. JSON complexity is checked before decoding to limit object-allocation amplification. Exceeding a log limit reports the chain as unverified; exceeding an artifact or anchor limit prevents a verified result.
