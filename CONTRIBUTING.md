# Contributing

operator-harness is licensed AGPL-3.0-or-later, and the maintainer also offers it under a commercial license.
To make that possible, every contribution needs a sign-off agreeing that you may license it and
that the maintainer may relicense it (including commercially). Add this line to each commit:

    Signed-off-by: Your Name <you@example.com>

and state in your pull request: "I agree my contribution may be relicensed by the maintainer."
Pull requests without it can't be merged.

Run `uv run ruff check .` and `uv run pytest -n auto` before opening a PR. Tests that need Docker or WSL skip themselves when it is unavailable; CI runs the Docker ones on Linux.

## Repository layout

- `operator_core/` - the package. Core run loop: `engine/`, `policy/`, `runners/`, `tools/`, `provider/`, `isolated_workspace.py`, `tiers.py`, `run_log.py`/`chain.py`/`verify.py`. Optional component: `mcp/` (sandbox-only MCP server).
- `tests/` - one folder per area, mirroring `operator_core/`: `policy`, `engine`, `tools`, `runners`, `provider`, `mcp`, `cli`, `runlog`, `isolated`, `e2e`. `adversarial/` holds the security suites and `regressions/` holds fixes for past bugs. Shared helpers: `scripted.py` (fake provider), `conftest.py`, `docker_support.py`.
- `docs/` - user docs (`usage.md`, `isolated-runs.md`, `runners.md`, `run-logs.md`, `mcp.md`) and `docs/archive/` for historical plans and security review notes. `docs/index.html` is the GitHub Pages landing page.
- `README.md` (overview), `ARCHITECTURE.md` (design), `SECURITY.md` (threat model).

