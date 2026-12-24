# Contributing

operator-harness is licensed AGPL-3.0-or-later, and the maintainer also offers it under a commercial license.
To make that possible, every contribution needs a sign-off agreeing that you may license it and
that the maintainer may relicense it (including commercially). Add this line to each commit:

    Signed-off-by: Your Name <you@example.com>

and state in your pull request: "I agree my contribution may be relicensed by the maintainer."
Pull requests without it can't be merged.

Run `uv run ruff check .` and `uv run pytest -n auto` before opening a PR. Tests that need Docker or WSL skip themselves when it is unavailable; CI runs the Docker ones on Linux.

## Repository layout

- `operator_core/`: the package. [ARCHITECTURE.md](ARCHITECTURE.md) has a code map.
- `tests/`: one folder per area, plus `adversarial/` for attacks and `regressions/` for past bugs. Shared helpers are in `scripted.py` (fake provider), `docker_support.py` and `conftest.py`.
- `docs/`: `usage.md` is the user guide. `index.html` is the GitHub Pages site.

Each fact belongs in one document; link to it instead of repeating it. `tests/cli/test_docs.py` checks links, file paths and documented options.
