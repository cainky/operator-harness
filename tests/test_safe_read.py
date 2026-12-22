"""Workspace file reads must not hang on a FIFO, load a huge file, or follow a symlink."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from pathlib import Path

import pytest

from operator_core.tools._safe_read import (
    FileTooLargeError,
    NotRegularFileError,
    read_regular_file,
)
from operator_core.tools.filesystem import apply_patch, read_file

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="FIFOs/O_NOFOLLOW are POSIX")


def _run_with_deadline(fn, seconds=5.0):
    """Run fn in a thread; fail (instead of hanging the suite) if it blocks."""
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), "read blocked"
    if "error" in box:
        raise box["error"]
    return box["value"]


def test_regular_file_round_trip(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"hello")
    assert read_regular_file(f, 10) == b"hello"


def test_oversized_file_refused_from_metadata(tmp_path):
    f = tmp_path / "big.bin"
    with open(f, "wb") as fh:
        fh.truncate(50 * 1024 * 1024)  # sparse: cheap to create, 50 MiB long
    with pytest.raises(FileTooLargeError) as exc:
        read_regular_file(f, 1024)
    assert exc.value.size == 50 * 1024 * 1024


def test_directory_refused(tmp_path):
    with pytest.raises(OSError):
        read_regular_file(tmp_path, 10)


@posix_only
def test_fifo_refused_without_blocking(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(NotRegularFileError):
        _run_with_deadline(lambda: read_regular_file(fifo, 10))


@posix_only
def test_symlink_refused(tmp_path):
    target = tmp_path / "real.txt"
    target.write_text("x")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    with pytest.raises(NotRegularFileError):
        read_regular_file(link, 10)


@posix_only
def test_engine_read_file_on_fifo_returns_error(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    result = _run_with_deadline(lambda: read_file("pipe", tmp_path))
    assert not result.success
    assert result.error_code == "IO_ERROR"  # it exists; "NOT_FOUND" would mislead the model


@posix_only
def test_engine_apply_patch_on_fifo_returns_error(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    patch = "--- a/pipe\n+++ b/pipe\n@@ -1 +1 @@\n-a\n+b\n"
    result = _run_with_deadline(lambda: apply_patch("pipe", patch, tmp_path))
    assert not result.success


def test_engine_apply_patch_refuses_huge_file(tmp_path):
    f = tmp_path / "huge.txt"
    with open(f, "wb") as fh:
        fh.truncate(64 * 1024 * 1024)
    patch = "--- a/huge.txt\n+++ b/huge.txt\n@@ -1 +1 @@\n-a\n+b\n"
    result = apply_patch("huge.txt", patch, tmp_path)
    assert not result.success and result.error_code == "TOO_LARGE"


def _sandbox(tmp_path):
    from unittest.mock import patch as mpatch

    from operator_core.mcp.sandbox import SandboxManager

    with mpatch("operator_core.mcp.sandbox.DockerRunner"):
        sandbox = SandboxManager(workspace=tmp_path / "ws")
    sandbox._runner._container_id = None
    return sandbox


def test_sandbox_read_refuses_huge_file(tmp_path):
    from operator_core.mcp.sandbox import handle_sandbox_read

    sb = _sandbox(tmp_path)
    with open(sb.workspace / "huge.bin", "wb") as fh:
        fh.truncate(64 * 1024 * 1024)
    import tracemalloc

    tracemalloc.start()
    try:
        r = asyncio.run(handle_sandbox_read(sb, {"path": "huge.bin"}))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert r["isError"]
    assert "too large" in r["content"][0]["text"].lower()
    assert peak < 8 * 1024 * 1024, f"loaded the file: peak {peak} bytes"


@posix_only
def test_sandbox_read_on_fifo_does_not_hang_and_releases_lock(tmp_path):
    from operator_core.mcp.sandbox import handle_sandbox_read

    sb = _sandbox(tmp_path)
    os.mkfifo(sb.workspace / "pipe")

    r = _run_with_deadline(lambda: asyncio.run(handle_sandbox_read(sb, {"path": "pipe"})))
    assert r["isError"]
    assert not sb._lock.locked()


@posix_only
def test_sandbox_patch_on_fifo_does_not_hang(tmp_path):
    from operator_core.mcp.sandbox import handle_sandbox_patch

    sb = _sandbox(tmp_path)
    os.mkfifo(sb.workspace / "pipe")

    r = _run_with_deadline(lambda: asyncio.run(
        handle_sandbox_patch(sb, {"path": "pipe", "old_text": "a", "new_text": "b"})))
    assert r["isError"]


def test_missing_file_is_oserror(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_regular_file(Path(tmp_path / "nope"), 10)
