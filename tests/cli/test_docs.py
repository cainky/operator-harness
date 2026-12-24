"""The documents must match the program: links, file paths, commands and options."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
import typer.main

from operator_core.cli import app
from operator_core.engine import BudgetConfig, ExitCode

ROOT = Path(__file__).parents[2]
DOCS = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")])
DOCS = [path for path in DOCS if path.name != "HANDOFF.md"]
COMMANDS = {
    name: {flag for option in command.params for flag in (*option.opts, *option.secondary_opts)}
    for name, command in typer.main.get_command(app).commands.items()
}
ALL_FLAGS = {flag for flags in COMMANDS.values() for flag in flags} | {"--help", "--version"}


def _anchors(text: str) -> set[str]:
    headings = re.findall(r"^#+ (.+)$", text, re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).strip().replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("path", DOCS, ids=lambda path: path.name)
def test_links_and_paths_exist(path):
    text = path.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith("http"):
            continue
        name, _, anchor = target.partition("#")
        linked = path.parent / name if name else path
        assert linked.exists(), target
        assert not anchor or anchor in _anchors(linked.read_text(encoding="utf-8")), target
    for name in re.findall(r"`((?:tests|operator_core|docs)/[\w/.]*)`", text):
        assert (ROOT / name).exists(), name


@pytest.mark.parametrize("path", [*DOCS, ROOT / "docs" / "index.html"], ids=lambda path: path.name)
def test_commands_and_options_exist(path):
    text = re.sub(r"\\\n\s*", " ", path.read_text(encoding="utf-8"))
    code = re.findall(r"^```\w*\n(.*?)^```|<pre>(.*?)</pre>", text, re.M | re.S)
    blocks = "\n".join("".join(pair) for pair in code)
    for line in re.findall(r"^(?:if |ExecStart=\S+ run )?operator-harness ([a-z].*)$", blocks, re.M):
        words = shlex.split(line, comments=True)
        assert words[0] in COMMANDS, line
        used = {word.partition("=")[0] for word in words if word.startswith("--")}
        assert used <= COMMANDS[words[0]] | {"--help"}, line
    for row in re.findall(r"^\| `(--[^|]*)\|", text, re.M):  # option tables
        assert set(re.findall(r"--[a-z-]+", row)) <= ALL_FLAGS, row


def test_guide_lists_the_real_exit_codes_and_limits():
    guide = (ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    assert re.findall(r"^\| (\d) \|", guide, re.M) == [str(code.value) for code in ExitCode]
    limits = BudgetConfig()
    for option, value in (("--max-steps", limits.max_steps), ("--timeout", limits.max_wall_time_s),
                          ("--context-tokens", limits.max_context_tokens),
                          ("--output-tokens", limits.max_output_tokens)):
        assert re.search(rf"^\| `{option}` \| {value}\b", guide, re.M), option
    assert (f"{limits.max_tool_calls} tool calls, {limits.max_consecutive_failures} failures in a row "
            f"or {limits.max_total_failures} in total") in guide
