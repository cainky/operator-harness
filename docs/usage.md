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

Safe mode asks for approval before file mutations and commands; it is not a read-only sandbox.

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
  --tier isolated \
  --yes \
  --json \
  --docker-image my-project-test-image \
  --check "pytest -q" \
  --patch-out ../ci-run.patch \
  --timeout 300
```

- `--tier isolated`: Work on a disposable copy and export a patch after checks pass
- `--yes`: Select YOLO mode (dangerous commands still prompt, and are denied under `--json`)
- `--json`: Output JSONL to stdout for parsing
- `--timeout`: Set appropriate timeout for CI

Use a trusted image that already contains the project's test dependencies. The patch path must be new and outside the workspace.
Review the patch, then apply it with `operator-harness apply-isolated-patch ../ci-run.patch --workspace .`. See [isolated-runs.md](isolated-runs.md) for patch application rules and limits.

### Parse results in CI

```bash
#!/bin/bash
operator-harness run "run tests" --workspace . --tier isolated --yes --json \
  --docker-image my-project-test-image --check "pytest -q" --patch-out ../ci-run.patch \
  > run.jsonl 2>run.log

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

`tool_result` events in `run.jsonl` record a one-line summary of each tool call (exit code, error code and message). Command stdout/stderr is not saved; the model receives up to 4,096 bytes of recent output across both streams, or less with a small context budget. Omitted output is marked as truncated. `artifacts/` is created empty.

```bash
cat .runs/20261210_143022_a1b2c3/run.jsonl | jq 'select(.event == "tool_result")'
```

### Debug with replay

```bash
operator-harness replay 20261210_143022_a1b2c3
# Read through the events to find where things went wrong
```

## Tips

1. **Start specific**: "Fix the bug in auth.py line 42" works better than "fix all bugs"
2. **Use Safe mode first**: When exploring unfamiliar code, start with `--mode safe`
3. **Set appropriate timeouts**: Long-running tests need `--timeout 600` or more
4. **Review run logs**: Check `tool_result` events in `run.jsonl` when commands fail
5. **Use JSON output in scripts**: `--json` gives machine-parseable output
6. **MCP server**: `mcp-serve` needs `--sandbox-workspace` and serves sandbox tools only; it is loopback-only unless you set `OPERATOR_HARNESS_MCP_TOKEN` and `--host`
