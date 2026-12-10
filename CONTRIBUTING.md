# Contributing

operator-harness is licensed AGPL-3.0-or-later, and the maintainer also offers it under a commercial license.
To make that possible, every contribution needs a sign-off agreeing that you may license it and
that the maintainer may relicense it (including commercially). Add this line to each commit:

    Signed-off-by: Your Name <you@example.com>

and state in your pull request: "I agree my contribution may be relicensed by the maintainer."
Pull requests without it can't be merged.

Run `uv run ruff check .` and `uv run pytest -m "not integration"` before opening a PR.
