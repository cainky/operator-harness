# Recipes

Each of these returns a patch and leaves the project alone. Run them from the project folder; `my-test-image` is a Docker image with your test tools ([how to build one](../README.md#install)).

```bash
operator-harness run "fix the failing tests" --tier isolated \
  --docker-image my-test-image --check "python -m pytest -q"

operator-harness run "fix all ruff errors" --tier isolated \
  --docker-image my-test-image --check "ruff check --no-cache ." --check "python -m pytest -q"
```

A longer task from a file:

```bash
operator-harness run - --tier isolated --docker-image my-test-image \
  --check "python -m pytest -q" < task.md
```

Tips:

- Be specific: "fix the rounding bug in `billing.py`" works better than "fix all bugs".
- Run the check yourself in the image first. A check that is broken for another reason, such as a missing dependency, sends the model in circles. `python -m pytest` puts the project folder on the import path; plain `pytest` may not.
- The model sees the check's output, not the command. If it needs to know the command, put it in the task.

## CI and scripts

```bash
if operator-harness run "fix the failing tests" --ci --tier isolated \
     --docker-image my-test-image --check "python -m pytest -q" \
     --patch-out ../fix.patch > run.jsonl 2> run.log
then
  echo "patch ready: ../fix.patch"
else
  cat run.log
fi

jq -r 'select(.event == "run_end") | .final_message' run.jsonl
```

`--ci` prints events as JSON and tightens the budgets. The exit code is 0 only when the checks passed and the patch was written. Review the patch before applying it, also in CI.

## Working on the project directly

Without `--tier isolated` the agent edits your files and runs commands on your machine. Use this only for a model and task you trust:

```bash
operator-harness run "add type hints to src/" --workspace . --check "python -m mypy src"
```

`--mode safe` asks before every change and command.

## Reading logs

```bash
operator-harness list --runs-dir ../.operator-runs
operator-harness report <run_id> --runs-dir ../.operator-runs
operator-harness explain <run_id> --runs-dir ../.operator-runs

# every tool call, and how long each took
jq 'select(.event == "tool_call")' ../.operator-runs/<run_id>/run.jsonl
jq 'select(.event == "tool_result") | {tool, duration_ms}' ../.operator-runs/<run_id>/run.jsonl
```

`tool_result` events hold a one-line summary with the exit code and error. Command output is shown to the model (the last 4,096 bytes, less with a small context budget) and is not saved, except for the output of a failed check.
