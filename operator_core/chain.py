"""Hash chain over run.jsonl, anchored outside the workspace.

Every event line extends a SHA-256 chain::

    h0 = sha256("operator-harness-chain-v1:" + run_id)
    hN = sha256(h(N-1) + line_N)            (line bytes as UTF-8, no newline)

The harness computes the chain in memory as it writes, so the head it reports is
the hash of what it actually logged, not of whatever is in the file. At the end of a
run the head is printed to stderr and saved as an *anchor* outside the workspace.
``replay --verify`` recomputes the chain from the file and compares it with the
anchor (or with ``--expect-head``): any edited, removed, reordered or added line
changes the head.

What this does and does not prove:

* It detects edits made to the log during the run (the model rewriting run.jsonl
  through a command) and edits made after the run by anyone who cannot also change
  the anchor you compare against.
* The anchor directory is owned by the same OS user. With the native or WSL runner a
  model command could also rewrite *older* runs' anchors. The printed head (in your
  terminal or CI log) is the copy the model cannot reach; with ``--runner docker`` the
  anchor directory is out of reach too.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

CHAIN_VERSION = "operator-harness-chain-v1"
ANCHOR_DIR_ENV = "OPERATOR_HARNESS_ANCHOR_DIR"
MAX_RUN_LOG_BYTES = 64 * 1024 * 1024
MAX_RUN_LOG_LINE_BYTES = 8 * 1024 * 1024
MAX_RUN_LOG_LINES = 20_000
MAX_RUN_LOG_TOTAL_JSON_STRUCTURAL_CHARS = 1_000_000
MAX_ANCHOR_BYTES = 64 * 1024
MAX_JSON_STRUCTURAL_CHARS = 20_000
MAX_JSON_NESTING = 128


class RunLogLimitError(ValueError):
    """A run log exceeds a verification resource limit."""

    def __init__(self, message: str, line_number: int):
        super().__init__(message)
        self.line_number = line_number


class RunLogJsonComplexityError(ValueError):
    """A bounded log or anchor contains too many JSON values or nesting levels."""


def check_json_complexity(data: bytes) -> int:
    """Reject object-amplifying JSON before ``json.loads`` builds Python objects."""
    structural = 0
    depth = 0
    in_string = escaped = False
    for byte in data:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:
                escaped = True
            elif byte == 0x22:
                in_string = False
            continue
        if byte == 0x22:
            in_string = True
        elif byte in (0x7B, 0x7D, 0x5B, 0x5D, 0x2C, 0x3A):
            structural += 1
            if structural > MAX_JSON_STRUCTURAL_CHARS:
                raise RunLogJsonComplexityError("JSON structure exceeds verification limit")
            if byte in (0x7B, 0x5B):
                depth += 1
                if depth > MAX_JSON_NESTING:
                    raise RunLogJsonComplexityError("JSON nesting exceeds verification limit")
            elif byte in (0x7D, 0x5D):
                depth -= 1
    return structural


def genesis(run_id: str) -> bytes:
    return hashlib.sha256(f"{CHAIN_VERSION}:{run_id}".encode()).digest()


def extend(prev: bytes, line: str) -> bytes:
    return hashlib.sha256(prev + line.encode("utf-8")).digest()


def iter_log_lines(log_path: Path) -> Iterator[tuple[int, bytes]]:
    """Yield bounded physical JSONL lines from a no-follow anchored file read."""
    from operator_core.tools._anchored_fs import anchored_path
    from operator_core.tools._safe_read import FileTooLargeError

    log_path = Path(os.path.abspath(log_path))
    try:
        with anchored_path(log_path.parent, log_path) as safe_log:
            raw = safe_log.read(MAX_RUN_LOG_BYTES)
    except FileTooLargeError as exc:
        raise RunLogLimitError(
            f"Run log exceeds {MAX_RUN_LOG_BYTES} bytes", 1
        ) from exc

    line_number = 0
    offset = 0
    while offset < len(raw):
        lf = raw.find(b"\n", offset)
        cr = raw.find(b"\r", offset)
        endings = [index for index in (lf, cr) if index >= 0]
        if endings:
            end = min(endings)
            next_offset = end + 1
            if raw[end] == 13 and next_offset < len(raw) and raw[next_offset] == 10:
                next_offset += 1
        else:
            end = len(raw)
            next_offset = len(raw)
        line = raw[offset:end]
        if len(line) > MAX_RUN_LOG_LINE_BYTES:
            raise RunLogLimitError(
                f"Run log line exceeds {MAX_RUN_LOG_LINE_BYTES} bytes",
                line_number + 1,
            )
        if line_number >= MAX_RUN_LOG_LINES:
            raise RunLogLimitError(
                f"Run log exceeds {MAX_RUN_LOG_LINES} lines", line_number + 1
            )
        line_number += 1
        yield line_number, line
        offset = next_offset


def chain_of_file(log_path: Path, run_id: str) -> tuple[str, int]:
    """(head hex, number of chained lines) recomputed from a run.jsonl file."""
    head = genesis(run_id)
    count = 0
    for _, line in iter_log_lines(log_path):
        head = hashlib.sha256(head + line).digest()
        count += 1
    return head.hex(), count


def anchor_dir() -> Path:
    """Where anchors live: $OPERATOR_HARNESS_ANCHOR_DIR, else a per-user state dir."""
    override = os.environ.get(ANCHOR_DIR_ENV)
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base / "operator-harness" / "anchors"


def _anchor_path(run_id: str) -> Path:
    if not run_id or any(c in run_id for c in "/\\:") or run_id in (".", ".."):
        raise ValueError(f"unsafe run id for an anchor file: {run_id!r}")
    return anchor_dir() / f"{run_id}.json"


def write_anchor(run_id: str, head: str, events: int, log_path: Path) -> Path:
    from operator_core.tools._anchored_fs import anchored_path

    path = _anchor_path(run_id)
    doc = {"version": CHAIN_VERSION, "run_id": run_id, "chain_head": head,
           "events": events, "log_path": str(log_path)}
    # The model may run as the same OS user with native/WSL runners. A private
    # per-user anchor directory is therefore not a trust boundary: it can be
    # replaced with a symlink/junction between commands. Anchor the complete
    # path from the filesystem root and use descriptor/handle-relative atomic
    # creation so a swapped parent cannot redirect this host-side write.
    with anchored_path(Path(path.anchor), path, create_parents=True) as safe_anchor:
        safe_anchor.write(json.dumps(doc, indent=2).encode("utf-8"), durable=True)
    return path


def read_anchor(run_id: str) -> dict | None:
    try:
        from operator_core.tools._anchored_fs import anchored_path

        path = _anchor_path(run_id)
        with anchored_path(path.parent, path) as safe_anchor:
            raw = safe_anchor.read(MAX_ANCHOR_BYTES)
        check_json_complexity(raw)
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError, RecursionError):
        return None
    if not isinstance(doc, dict):
        return None
    head = doc.get("chain_head")
    if (
        doc.get("version") != CHAIN_VERSION
        or doc.get("run_id") != run_id
        or not isinstance(head, str)
        or len(head) != 64
        or any(char not in "0123456789abcdefABCDEF" for char in head)
    ):
        return None
    return doc
