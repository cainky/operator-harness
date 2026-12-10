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
from pathlib import Path

CHAIN_VERSION = "operator-harness-chain-v1"
ANCHOR_DIR_ENV = "OPERATOR_HARNESS_ANCHOR_DIR"


def genesis(run_id: str) -> bytes:
    return hashlib.sha256(f"{CHAIN_VERSION}:{run_id}".encode()).digest()


def extend(prev: bytes, line: str) -> bytes:
    return hashlib.sha256(prev + line.encode("utf-8")).digest()


def chain_of_file(log_path: Path, run_id: str) -> tuple[str, int]:
    """(head hex, number of chained lines) recomputed from a run.jsonl file."""
    head = genesis(run_id)
    count = 0
    with open(log_path, encoding="utf-8", newline="") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line:
                head = extend(head, line)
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
    path = _anchor_path(run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"version": CHAIN_VERSION, "run_id": run_id, "chain_head": head,
           "events": events, "log_path": str(log_path)}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_anchor(run_id: str) -> dict | None:
    try:
        doc = json.loads(_anchor_path(run_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and isinstance(doc.get("chain_head"), str) else None
