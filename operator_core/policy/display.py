"""Show model-chosen values to a human approver exactly, and only as plain text.

An approval is only as good as what the person sees. Every value here comes
from the model, so it is shown in full and any character that could change how
the terminal draws it (ESC sequences, carriage return, backspace, newline,
bidirectional overrides, zero-width characters) is replaced by a visible escape.
"""

from __future__ import annotations

import shlex
import unicodedata

# Characters a model could use to fake or hide parts of a prompt.
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"})

# Longest file content shown inline in a write prompt.
MAX_CONTENT_PREVIEW = 2000


def visible(value: object) -> str:
    """`value` as one line of plain text with every control/format character escaped."""
    out: list[str] = []
    for ch in str(value):
        if unicodedata.category(ch) in _HIDDEN_CATEGORIES:
            code = ord(ch)
            if ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif code <= 0xFF:
                out.append(f"\\x{code:02x}")
            elif code <= 0xFFFF:
                out.append(f"\\u{code:04x}")
            else:
                out.append(f"\\U{code:08x}")
        else:
            out.append(ch)
    return "".join(out)


def visible_lines(text: str) -> str:
    """Multi-line text (a patch, file content): real newlines kept, all else escaped."""
    return "\n".join(visible(line) for line in str(text).split("\n"))


def show_command(argv: list) -> str:
    """The full command, every argument quoted and escaped, nothing elided."""
    return shlex.join(visible(a) for a in argv)


def content_preview(content: str, limit: int = MAX_CONTENT_PREVIEW) -> str:
    """File content for a write prompt; says plainly when it is cut short."""
    text = str(content)
    if len(text) <= limit:
        return visible_lines(text)
    return (visible_lines(text[:limit])
            + f"\n... ({len(text) - limit} more characters not shown)")
