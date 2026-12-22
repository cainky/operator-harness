"""Tests for MCP sandbox tools: SandboxManager + 5 tool handlers + server integration."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from operator_core.mcp.sandbox import (
    MAX_CMD_ITEM_LEN,
    MAX_CMD_ITEMS,
    MAX_READ_BYTES,
    MAX_WRITE_BYTES,
    SandboxManager,
    handle_sandbox_exec,
    handle_sandbox_list,
    handle_sandbox_patch,
    handle_sandbox_read,
    handle_sandbox_write,
)
from operator_core.sensitive import SensitivePathChecker
from operator_core.tools.command import CmdResult
from operator_core.tools.filesystem import list_dir

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sandbox(tmp_path: Path) -> SandboxManager:
    """Create a SandboxManager with mocked DockerRunner (no real Docker)."""
    with patch("operator_core.mcp.sandbox.DockerRunner") as mock_cls:
        mock_runner = MagicMock()
        mock_runner._container_id = None
        mock_cls.return_value = mock_runner
        sandbox = SandboxManager(workspace=tmp_path / "ws")
    return sandbox


def _is_error(result: dict) -> bool:
    return result.get("isError", False)


def _text(result: dict) -> str:
    return result["content"][0]["text"]


def _data(result: dict) -> dict:
    return result.get("data", {})


@pytest.mark.asyncio
async def test_docker_image_inspection_timeout_returns_mcp_error(tmp_path, monkeypatch):
    import subprocess

    from operator_core.runners.docker.runner import DockerRunner

    sandbox = _make_sandbox(tmp_path)
    runner = DockerRunner.__new__(DockerRunner)
    runner.image = "example/image:tag"
    runner._container_id = None
    runner._workspace_root = None
    sandbox._runner = runner
    monkeypatch.setattr(runner, "_reap_orphaned_created_containers", lambda: None)
    with patch("operator_core.runners.docker.ctl._subproc.run", side_effect=
               subprocess.TimeoutExpired(["docker", "image", "inspect"], 10)), \
         patch("operator_core.runners.docker.runner.create_container") as create:
        result = await handle_sandbox_exec(sandbox, {"cmd": ["python", "--version"]})
    assert _is_error(result)
    assert _data(result)["error_code"] == "EXECUTION_ERROR"
    assert "docker image inspect timed out" in _text(result).lower()
    create.assert_not_called()


@pytest.mark.parametrize(
    ("handler", "arguments"),
    [
        (handle_sandbox_read, {"path": "target.txt"}),
        (handle_sandbox_write, {"path": "new.txt", "content": "changed"}),
        (handle_sandbox_list, {}),
        (
            handle_sandbox_patch,
            {"path": "target.txt", "old_text": "before", "new_text": "after"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_host_workspace_tools_fail_closed_if_container_cleanup_is_unconfirmed(
    tmp_path, handler, arguments
):
    sandbox = _make_sandbox(tmp_path)
    target = sandbox.workspace / "target.txt"
    target.write_text("before")
    sandbox._runner._container_id = "possibly-live-container"
    sandbox._runner.cleanup_container.return_value = False

    result = await handler(sandbox, arguments)

    assert _is_error(result)
    assert _data(result)["error_code"] == "KILL_FAILED"
    sandbox._runner.cleanup_container.assert_called_once_with()
    assert target.read_text() == "before"
    assert not (sandbox.workspace / "new.txt").exists()


@pytest.mark.asyncio
async def test_host_workspace_access_resumes_after_cleanup_retry_succeeds(tmp_path):
    sandbox = _make_sandbox(tmp_path)
    sandbox._runner._container_id = "leftover-container"

    def remove_container():
        sandbox._runner._container_id = None
        return True

    sandbox._runner.cleanup_container.side_effect = remove_container
    result = await handle_sandbox_write(
        sandbox, {"path": "recovered.txt", "content": "safe again"}
    )

    assert not _is_error(result)
    assert (sandbox.workspace / "recovered.txt").read_text() == "safe again"
    sandbox._runner.cleanup_container.assert_called_once_with()


@pytest.mark.asyncio
async def test_commands_work_after_host_access_retries_container_cleanup(tmp_path):
    from operator_core.runners.docker.runner import DockerRunner
    from operator_core.tools.command import CmdResult

    sandbox = _make_sandbox(tmp_path)
    docker_runner = DockerRunner.__new__(DockerRunner)
    docker_runner._container_id = "leftover-container"
    docker_runner._workspace_root = sandbox.workspace
    docker_runner._pending_create = False
    sandbox._runner = docker_runner

    with patch("operator_core.runners.docker.runner.kill_container"), \
         patch("operator_core.runners.docker.runner.rm_container", return_value=True), \
         patch.object(docker_runner, "_ensure_container", return_value="fresh-container"), \
         patch("operator_core.runners.docker.runner.exec_cmd",
               return_value=CmdResult(success=True, exit_code=0, stdout="ok")) as execute:
        write = await handle_sandbox_write(sandbox, {"path": "recovered.txt", "content": "safe"})
        result = await handle_sandbox_exec(sandbox, {"cmd": ["python", "--version"]})

    assert not _is_error(write)
    assert not _is_error(result), _text(result)
    execute.assert_called_once()


@pytest.mark.asyncio
async def test_container_retry_does_not_hide_unconfirmed_docker_client_cleanup(tmp_path):
    from operator_core.runners.docker.runner import DockerRunner

    sandbox = _make_sandbox(tmp_path)
    docker_runner = DockerRunner.__new__(DockerRunner)
    docker_runner._container_id = "leftover-container"
    docker_runner._workspace_root = sandbox.workspace
    sandbox._runner = docker_runner
    with patch.object(docker_runner, "_ensure_container", return_value="leftover-container"), \
         patch("operator_core.runners.docker.runner.exec_cmd", return_value=CmdResult(
             success=False, error_code="KILL_FAILED", error_message="client cleanup failed"
         )), \
         patch("operator_core.runners.docker.runner.kill_container"), \
         patch("operator_core.runners.docker.runner.rm_container", side_effect=[False, True]):
        response = await handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})
        assert _is_error(response)
        write = await handle_sandbox_write(sandbox, {"path": "unsafe.txt", "content": "x"})
        assert _is_error(write)
        assert not (sandbox.workspace / "unsafe.txt").exists()
        assert docker_runner.close() is False


@pytest.mark.asyncio
async def test_cancelled_cleanup_keeps_lock_without_blocking_event_loop(tmp_path):
    from contextlib import suppress

    sandbox = _make_sandbox(tmp_path)
    sandbox._runner._container_id = "leftover-container"
    entered, release = threading.Event(), threading.Event()

    def blocking_cleanup():
        entered.set()
        release.wait(timeout=3)
        return False

    sandbox._runner.cleanup_container.side_effect = blocking_cleanup
    first = asyncio.create_task(handle_sandbox_write(sandbox, {"path": "x", "content": "x"}))
    second = None
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        assert not first.done()
        second = asyncio.create_task(handle_sandbox_list(sandbox, {}))
        first.cancel()
        await asyncio.sleep(0.05)
        first.cancel()
        await asyncio.sleep(0.05)
        assert not first.done()
        assert not second.done()
        assert sandbox._runner.cleanup_container.call_count == 1
    finally:
        release.set()
        with suppress(asyncio.CancelledError):
            await first
        if second is not None:
            result = await second
            assert _data(result)["error_code"] == "KILL_FAILED"
    assert not (sandbox.workspace / "x").exists()


@pytest.mark.asyncio
async def test_cleanup_exception_blocks_host_access(tmp_path):
    sandbox = _make_sandbox(tmp_path)
    sandbox._runner._container_id = "leftover-container"
    sandbox._runner.cleanup_container.side_effect = OSError("private detail")

    result = await handle_sandbox_write(sandbox, {"path": "x", "content": "x"})

    assert _data(result)["error_code"] == "KILL_FAILED"
    assert not (sandbox.workspace / "x").exists()


@pytest.mark.parametrize("operation", ["read", "list", "write", "patch"])
@pytest.mark.asyncio
async def test_cancelled_file_operation_keeps_lock_and_event_loop_responsive(
    tmp_path, monkeypatch, operation
):
    from contextlib import contextmanager, suppress

    import operator_core.mcp.sandbox as sandbox_module
    from operator_core.tools.command import CmdResult

    sandbox = _make_sandbox(tmp_path)
    sandbox._runner.run_cmd.return_value = CmdResult(success=True, exit_code=0)
    (sandbox.workspace / "target.txt").write_text("before", encoding="utf-8")
    entered, release = threading.Event(), threading.Event()

    def block():
        entered.set()
        release.wait(timeout=3)

    if operation in ("read", "list"):
        name = "read_file" if operation == "read" else "list_dir"
        original = getattr(sandbox_module, name)

        def delayed(*args, **kwargs):
            block()
            return original(*args, **kwargs)

        monkeypatch.setattr(sandbox_module, name, delayed)
    else:
        original_anchor = sandbox_module.anchored_path

        @contextmanager
        def delayed_anchor(*args, **kwargs):
            block()
            with original_anchor(*args, **kwargs) as anchored:
                yield anchored

        monkeypatch.setattr(sandbox_module, "anchored_path", delayed_anchor)

    handlers = {
        "read": (handle_sandbox_read, {"path": "target.txt"}),
        "list": (handle_sandbox_list, {}),
        "write": (handle_sandbox_write, {"path": "target.txt", "content": "after"}),
        "patch": (handle_sandbox_patch, {
            "path": "target.txt", "old_text": "before", "new_text": "after"
        }),
    }
    handler, arguments = handlers[operation]
    first = asyncio.create_task(handler(sandbox, arguments))
    second = None
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        assert not first.done()
        second = asyncio.create_task(handle_sandbox_exec(sandbox, {"cmd": ["python", "--version"]}))
        first.cancel()
        await asyncio.sleep(0.05)
        first.cancel()
        await asyncio.sleep(0.05)
        assert not first.done()
        assert not second.done()
        sandbox._runner.run_cmd.assert_not_called()
    finally:
        release.set()
        with suppress(asyncio.CancelledError):
            await first
        if second is not None:
            result = await second
            assert not _is_error(result), _text(result)
            sandbox._runner.run_cmd.assert_called_once()
    if operation in ("write", "patch"):
        assert (sandbox.workspace / "target.txt").read_text(encoding="utf-8") == "after"


@pytest.mark.asyncio
async def test_cancelled_queued_sandbox_write_does_not_start(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress

    import operator_core.mcp.sandbox as sandbox_module

    sandbox = _make_sandbox(tmp_path)
    entered, release = threading.Event(), threading.Event()
    queued = asyncio.Event()
    original = sandbox_module.run_owned_sync

    async def marked(*args, **kwargs):
        queued.set()
        return await original(*args, **kwargs)

    monkeypatch.setattr(sandbox_module, "run_owned_sync", marked)
    loop = asyncio.get_running_loop()
    old_executor = loop._default_executor
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)

    def occupy_worker():
        entered.set()
        release.wait(timeout=5)

    executor.submit(occupy_worker)
    task = None
    try:
        assert entered.wait(timeout=1)
        task = asyncio.create_task(handle_sandbox_write(sandbox, {"path": "x", "content": "after"}))
        await asyncio.wait_for(queued.wait(), timeout=2)
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
    finally:
        release.set()
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        executor.shutdown(wait=True)
        loop._default_executor = old_executor

    assert not (sandbox.workspace / "x").exists()


# ---------------------------------------------------------------------------
# SandboxManager init
# ---------------------------------------------------------------------------


class TestSandboxManagerInit:
    def test_workspace_created(self, tmp_path):
        ws = tmp_path / "new_ws"
        sandbox = _make_sandbox(tmp_path)
        assert sandbox.workspace.exists()
        assert sandbox.workspace.is_dir()

    def test_close_returns_container_removal_status(self, tmp_path):
        sandbox = _make_sandbox(tmp_path)
        sandbox._runner.close.return_value = False

        assert sandbox.close() is False
        sandbox._runner.close.assert_called_once_with()

    @pytest.mark.skipif(
        __import__("sys").platform == "win32",
        reason="Dangerous root check for / is Linux-only",
    )
    def test_rejects_dangerous_root_posix(self, tmp_path):
        with patch("operator_core.mcp.sandbox.DockerRunner"):
            with pytest.raises(ValueError, match="dangerous workspace root"):
                SandboxManager(workspace=Path("/"))

    @pytest.mark.skipif(
        __import__("sys").platform != "win32",
        reason="Drive root check is Windows-only",
    )
    def test_rejects_dangerous_root_windows(self, tmp_path):
        with patch("operator_core.mcp.sandbox.DockerRunner"):
            with pytest.raises(ValueError, match="dangerous workspace root"):
                SandboxManager(workspace=Path("C:\\"))

    def test_rejects_symlink_workspace(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        try:
            link.symlink_to(real)
        except OSError:
            pytest.skip("Cannot create symlinks on this platform")

        with patch("operator_core.mcp.sandbox.DockerRunner"):
            with pytest.raises(ValueError, match="symlink"):
                SandboxManager(workspace=link)


# ---------------------------------------------------------------------------
# sandbox_read
# ---------------------------------------------------------------------------


class TestSandboxRead:
    @pytest.fixture
    def sandbox(self, tmp_path):
        s = _make_sandbox(tmp_path)
        return s

    @pytest.mark.asyncio
    @pytest.mark.parametrize("offset,limit,content,total,truncated", [
        (0, 1, "one\u2028inside", 3, True),
        (1, 2, "two\nthree", 3, False),
        (0, 0, "", 3, True),
        (8, 2, "", 3, False),
        (-2, -1, "", 3, True),
    ])
    async def test_read_pagination_contract(self, sandbox, offset, limit, content, total, truncated):
        (sandbox.workspace / "lines.txt").write_bytes("one\u2028inside\ntwo\r\nthree".encode())

        result = await handle_sandbox_read(sandbox, {"path": "lines.txt", "offset": offset, "limit": limit})

        assert not _is_error(result)
        assert _text(result) == content
        assert _data(result)["total_lines"] == total
        assert _data(result)["offset"] == max(0, offset)
        assert _data(result)["truncated"] is truncated

    @pytest.mark.asyncio
    async def test_read_existing_file(self, sandbox):
        (sandbox.workspace / "hello.txt").write_text("line1\nline2\nline3\n")
        result = await handle_sandbox_read(sandbox, {"path": "hello.txt"})
        assert not _is_error(result)
        assert "line1" in _text(result)
        assert _data(result)["total_lines"] == 3

    @pytest.mark.asyncio
    async def test_read_preserves_non_newline_separators(self, sandbox):
        first_line = "a\u2028b\vc\rd"
        (sandbox.workspace / "separators.txt").write_bytes((first_line + "\nnext\n").encode())
        result = await handle_sandbox_read(sandbox, {"path": "separators.txt", "offset": 0, "limit": 1})
        assert not _is_error(result)
        assert _text(result) == first_line
        assert _data(result)["total_lines"] == 2
        assert _data(result)["truncated"] is True

    @pytest.mark.asyncio
    async def test_read_rejects_hardlink_to_outside_file(self, sandbox, tmp_path):
        outside = tmp_path / "outside-secret.txt"
        outside.write_text("outside secret")
        try:
            os.link(outside, sandbox.workspace / "notes.txt")
        except OSError as exc:
            pytest.skip(f"Cannot create hard link: {exc}")

        result = await handle_sandbox_read(sandbox, {"path": "notes.txt"})

        assert _is_error(result)
        assert "outside secret" not in _text(result)

    @pytest.mark.asyncio
    async def test_read_nonexistent_file(self, sandbox):
        result = await handle_sandbox_read(sandbox, {"path": "nope.txt"})
        assert _is_error(result)
        assert "not found" in _text(result).lower()

    @pytest.mark.asyncio
    async def test_read_path_escape_blocked(self, sandbox):
        result = await handle_sandbox_read(sandbox, {"path": "../../etc/passwd"})
        assert _is_error(result)
        assert "blocked" in _text(result).lower() or "not allowed" in _text(result).lower()

    @pytest.mark.asyncio
    async def test_read_offset_limit(self, sandbox):
        content = "\n".join(f"line{i}" for i in range(20))
        (sandbox.workspace / "lines.txt").write_text(content)
        result = await handle_sandbox_read(
            sandbox, {"path": "lines.txt", "offset": 5, "limit": 3}
        )
        assert not _is_error(result)
        text = _text(result)
        assert "line5" in text
        assert "line7" in text
        assert "line8" not in text
        assert _data(result)["lines_returned"] == 3
        assert _data(result)["truncated"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", ["offset", "limit"])
    async def test_read_rejects_non_integer_pagination(self, sandbox, field):
        (sandbox.workspace / "lines.txt").write_text("a\nb\n")

        result = await handle_sandbox_read(
            sandbox, {"path": "lines.txt", field: "invalid"}
        )

        assert _is_error(result)
        assert f"{field} must be an integer" in _text(result)

    @pytest.mark.asyncio
    async def test_read_large_file_rejected(self, sandbox):
        # Write file larger than MAX_READ_BYTES
        big = "x" * (MAX_READ_BYTES + 100)
        (sandbox.workspace / "big.txt").write_text(big)
        result = await handle_sandbox_read(sandbox, {"path": "big.txt"})
        assert _is_error(result)
        assert "too large" in _text(result).lower()
        assert _data(result)["total_bytes"] == len(big)

    @pytest.mark.asyncio
    async def test_read_binary_detected(self, sandbox):
        (sandbox.workspace / "bin.dat").write_bytes(b"hello\x00world")
        result = await handle_sandbox_read(sandbox, {"path": "bin.dat"})
        assert not _is_error(result)
        assert _data(result)["is_binary"] is True
        assert "(binary file)" in _text(result)

    @pytest.mark.asyncio
    async def test_read_directory_error(self, sandbox):
        (sandbox.workspace / "subdir").mkdir()
        result = await handle_sandbox_read(sandbox, {"path": "subdir"})
        assert _is_error(result)
        assert "directory" in _text(result).lower()

    @pytest.mark.asyncio
    async def test_read_returns_hash(self, sandbox):
        (sandbox.workspace / "hashed.txt").write_text("test content")
        result = await handle_sandbox_read(sandbox, {"path": "hashed.txt"})
        assert not _is_error(result)
        h = _data(result)["content_hash"]
        assert isinstance(h, str)
        assert len(h) == 12


# ---------------------------------------------------------------------------
# sandbox_write
# ---------------------------------------------------------------------------


class TestSandboxWrite:
    @pytest.fixture
    def sandbox(self, tmp_path):
        return _make_sandbox(tmp_path)

    @pytest.mark.asyncio
    async def test_write_rejects_lone_surrogates_without_changing_file(self, sandbox):
        target = sandbox.workspace / "out.txt"
        target.write_text("original")

        result = await handle_sandbox_write(sandbox, {"path": "out.txt", "content": "bad\ud800"})

        assert _is_error(result)
        assert "content" in _text(result).lower()
        assert target.read_text() == "original"

    @pytest.mark.asyncio
    async def test_write_new_file(self, sandbox):
        result = await handle_sandbox_write(
            sandbox, {"path": "out.txt", "content": "hello world"}
        )
        assert not _is_error(result)
        assert (sandbox.workspace / "out.txt").read_text() == "hello world"
        assert _data(result)["bytes_written"] == len(b"hello world")
        assert len(_data(result)["new_hash"]) == 12

    @pytest.mark.asyncio
    async def test_write_creates_parent_dirs(self, sandbox):
        result = await handle_sandbox_write(
            sandbox, {"path": "a/b/c.txt", "content": "nested"}
        )
        assert not _is_error(result)
        assert (sandbox.workspace / "a" / "b" / "c.txt").read_text() == "nested"

    @pytest.mark.asyncio
    async def test_write_path_escape_blocked(self, sandbox):
        result = await handle_sandbox_write(
            sandbox, {"path": "../../evil.txt", "content": "bad"}
        )
        assert _is_error(result)

    @pytest.mark.asyncio
    async def test_write_too_large(self, sandbox):
        big = "x" * (MAX_WRITE_BYTES + 100)
        result = await handle_sandbox_write(
            sandbox, {"path": "big.txt", "content": big}
        )
        assert _is_error(result)
        assert "too large" in _text(result).lower()


# ---------------------------------------------------------------------------
# sandbox_list
# ---------------------------------------------------------------------------


class TestSandboxList:
    @pytest.fixture
    def sandbox(self, tmp_path):
        s = _make_sandbox(tmp_path)
        (s.workspace / "file1.txt").write_text("a")
        (s.workspace / "file2.txt").write_text("b")
        (s.workspace / "subdir").mkdir()
        return s

    @pytest.mark.asyncio
    @pytest.mark.parametrize("limit", [0, 1, 10])
    async def test_listing_matches_filesystem_tool(self, sandbox, limit):
        (sandbox.workspace / ".env").write_text("private")
        expected = list_dir(".", sandbox.workspace, limit, sandbox._sensitive)

        result = await handle_sandbox_list(sandbox, {"max_entries": limit})

        assert not _is_error(result)
        data = _data(result)
        assert data["entries"] == [entry.model_dump() for entry in expected.entries]
        assert data["total_count"] == expected.total_count
        assert data["truncated"] == expected.truncated
        assert data["count_is_lower_bound"] == expected.count_is_lower_bound

    @pytest.mark.asyncio
    async def test_denied_directory_cannot_be_listed(self, sandbox):
        (sandbox.workspace / "vault").mkdir()
        (sandbox.workspace / "vault" / "private-name.txt").write_text("private")
        sandbox._sensitive = SensitivePathChecker(sandbox.workspace, extra_patterns=["/vault"])

        result = await handle_sandbox_list(sandbox, {"path": "vault"})

        assert _is_error(result)
        assert "private-name.txt" not in _text(result)

    @pytest.mark.asyncio
    async def test_listing_filters_using_resolved_directory_name(self, sandbox, monkeypatch):
        real = sandbox.workspace / "long-directory"
        real.mkdir()
        (real / "private.txt").write_text("private")
        (real / "public.txt").write_text("public")
        sandbox._sensitive = SensitivePathChecker(sandbox.workspace, extra_patterns=["/long-directory/private.txt"])
        monkeypatch.setattr("operator_core.tools.filesystem.validate_path", lambda *args: real)

        result = await handle_sandbox_list(sandbox, {"path": "alias"})

        assert not _is_error(result)
        assert [entry["name"] for entry in _data(result)["entries"]] == ["public.txt"]

    @pytest.mark.asyncio
    async def test_list_root(self, sandbox):
        result = await handle_sandbox_list(sandbox, {})
        assert not _is_error(result)
        entries = _data(result)["entries"]
        names = {e["name"] for e in entries}
        assert "file1.txt" in names
        assert "subdir" in names

    @pytest.mark.asyncio
    async def test_list_with_metadata(self, sandbox):
        result = await handle_sandbox_list(sandbox, {})
        entries = _data(result)["entries"]
        subdir = next(e for e in entries if e["name"] == "subdir")
        assert subdir["is_dir"] is True
        file1 = next(e for e in entries if e["name"] == "file1.txt")
        assert file1["is_dir"] is False
        assert file1["size"] > 0

    @pytest.mark.asyncio
    async def test_list_respects_max_entries(self, sandbox):
        result = await handle_sandbox_list(sandbox, {"max_entries": 1})
        assert not _is_error(result)
        entries = _data(result)["entries"]
        assert len(entries) == 1
        assert _data(result)["truncated"] is True

    @pytest.mark.asyncio
    async def test_zero_limit_does_not_claim_directory_is_empty(self, sandbox):
        result = await handle_sandbox_list(sandbox, {"max_entries": 0})

        assert not _is_error(result)
        assert _data(result)["truncated"] is True
        assert "empty directory" not in _text(result).lower()
        assert "3 more" in _text(result)

    @pytest.mark.asyncio
    async def test_empty_listing_reports_empty_only_when_scan_completed(self, sandbox, monkeypatch):
        (sandbox.workspace / "empty").mkdir()
        empty = await handle_sandbox_list(sandbox, {"path": "empty"})
        assert _text(empty) == "(empty directory)"

        monkeypatch.setattr("operator_core.tools.filesystem.MAX_LIST_SCAN_ENTRIES", 0)
        capped = await handle_sandbox_list(sandbox, {})
        assert _data(capped)["count_is_lower_bound"] is True
        assert "empty directory" not in _text(capped).lower()

    @pytest.mark.asyncio
    async def test_list_stops_scanning_after_entry_cap(self, sandbox, monkeypatch):
        for index in range(5):
            (sandbox.workspace / f"extra-{index}.txt").write_text("x")
        monkeypatch.setattr("operator_core.tools.filesystem.MAX_LIST_SCAN_ENTRIES", 3)

        result = await handle_sandbox_list(sandbox, {"max_entries": 2})

        assert not _is_error(result)
        data = _data(result)
        assert len(data["entries"]) <= 2
        assert data["total_count"] <= 3
        assert data["truncated"] is True
        assert data["count_is_lower_bound"] is True
        assert "scan limit" in _text(result)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [-1, True, "not-an-integer"])
    async def test_list_rejects_invalid_max_entries(self, sandbox, value):
        result = await handle_sandbox_list(sandbox, {"max_entries": value})

        assert _is_error(result)
        assert "max_entries" in _text(result)

    @pytest.mark.asyncio
    async def test_list_rejects_non_string_path(self, sandbox):
        result = await handle_sandbox_list(sandbox, {"path": []})

        assert _is_error(result)
        assert "path must be a string" in _text(result)

    @pytest.mark.asyncio
    async def test_list_path_escape_blocked(self, sandbox):
        result = await handle_sandbox_list(sandbox, {"path": "../../"})
        assert _is_error(result)

    @pytest.mark.asyncio
    async def test_list_nonexistent(self, sandbox):
        result = await handle_sandbox_list(sandbox, {"path": "nope"})
        assert _is_error(result)
        assert "not found" in _text(result).lower()


# ---------------------------------------------------------------------------
# sandbox_patch
# ---------------------------------------------------------------------------


class TestSandboxPatch:
    @pytest.fixture
    def sandbox(self, tmp_path):
        s = _make_sandbox(tmp_path)
        (s.workspace / "target.txt").write_text("hello world\ngoodbye world\n")
        return s

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", ["old_text", "new_text"])
    async def test_patch_rejects_lone_surrogates_without_changing_file(self, sandbox, field):
        target = sandbox.workspace / "target.txt"
        original = target.read_bytes()
        arguments = {"path": "target.txt", "old_text": "hello", "new_text": "hi"}
        arguments[field] = "bad\ud800"

        result = await handle_sandbox_patch(sandbox, arguments)

        assert _is_error(result)
        assert field in _text(result)
        assert target.read_bytes() == original

    @pytest.mark.asyncio
    async def test_successful_replace(self, sandbox):
        result = await handle_sandbox_patch(
            sandbox,
            {"path": "target.txt", "old_text": "hello world", "new_text": "hi there"},
        )
        assert not _is_error(result)
        content = (sandbox.workspace / "target.txt").read_text()
        assert "hi there" in content
        assert "hello world" not in content
        assert len(_data(result)["old_hash"]) == 12
        assert len(_data(result)["new_hash"]) == 12
        assert _data(result)["old_hash"] != _data(result)["new_hash"]

    @pytest.mark.asyncio
    async def test_old_text_not_found(self, sandbox):
        result = await handle_sandbox_patch(
            sandbox,
            {"path": "target.txt", "old_text": "NONEXISTENT", "new_text": "x"},
        )
        assert _is_error(result)
        assert "not found" in _text(result).lower()

    @pytest.mark.asyncio
    async def test_old_text_ambiguous(self, sandbox):
        # "world" appears twice
        result = await handle_sandbox_patch(
            sandbox,
            {"path": "target.txt", "old_text": "world", "new_text": "earth"},
        )
        assert _is_error(result)
        assert "2 times" in _text(result)

    @pytest.mark.asyncio
    async def test_patch_path_escape_blocked(self, sandbox):
        result = await handle_sandbox_patch(
            sandbox,
            {"path": "../../evil.txt", "old_text": "x", "new_text": "y"},
        )
        assert _is_error(result)

    @pytest.mark.asyncio
    async def test_patch_binary_rejected(self, sandbox):
        (sandbox.workspace / "bin.dat").write_bytes(b"\x00binary\x00data")
        result = await handle_sandbox_patch(
            sandbox,
            {"path": "bin.dat", "old_text": "binary", "new_text": "text"},
        )
        assert _is_error(result)
        assert "binary" in _text(result).lower()

    @pytest.mark.asyncio
    async def test_patch_file_not_found(self, sandbox):
        result = await handle_sandbox_patch(
            sandbox,
            {"path": "nope.txt", "old_text": "x", "new_text": "y"},
        )
        assert _is_error(result)
        assert "not found" in _text(result).lower()


# ---------------------------------------------------------------------------
# sandbox_exec (requires Docker — skip if unavailable)
# ---------------------------------------------------------------------------


def _docker_available() -> bool:
    try:
        from operator_core.runners.docker.detect import docker_available

        return docker_available()
    except Exception:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not _docker_available(), reason="Docker not available")
class TestSandboxExecDocker:
    """These tests create real Docker containers."""

    @pytest.fixture
    def sandbox(self, tmp_path):
        sandbox = SandboxManager(workspace=tmp_path / "ws")
        yield sandbox
        sandbox.close()

    @pytest.mark.asyncio
    async def test_simple_command(self, sandbox):
        result = await handle_sandbox_exec(
            sandbox, {"cmd": ["python", "--version"]}
        )
        assert not _is_error(result)
        assert "python" in _text(result).lower()
        assert _data(result)["exit_code"] == 0

    @pytest.mark.asyncio
    async def test_transient_container_cleanup_failure_recovers(self, sandbox, monkeypatch):
        import operator_core.runners.docker.runner as docker_runner

        real_remove = docker_runner.rm_container
        attempts = 0

        def fail_once(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return False
            return real_remove(*args, **kwargs)

        monkeypatch.setattr(docker_runner, "rm_container", fail_once)
        first = await handle_sandbox_exec(sandbox, {"cmd": ["python", "--version"]})
        assert _is_error(first)
        assert _data(first)["error_code"] == "KILL_FAILED"

        write = await handle_sandbox_write(sandbox, {"path": "recovered.txt", "content": "ok"})
        assert not _is_error(write), _text(write)
        second = await handle_sandbox_exec(sandbox, {"cmd": ["python", "--version"]})
        assert not _is_error(second), _text(second)
        assert (sandbox.workspace / "recovered.txt").read_text() == "ok"
        assert attempts >= 3

    @pytest.mark.asyncio
    async def test_nonzero_exit(self, sandbox):
        result = await handle_sandbox_exec(
            sandbox, {"cmd": ["python", "--operator-harness-invalid-option"]}
        )
        assert _is_error(result)
        assert _data(result)["exit_code"] != 0

    @pytest.mark.asyncio
    async def test_timeout(self, sandbox):
        # This test covers Docker timeout cleanup; policy gating is tested
        # separately, so grant this synthetic sleep command for this case only.
        from operator_core.policy.engine import PolicyDecision, PolicyEngine, PolicyResult

        with patch.object(
            PolicyEngine,
            "check_command",
            return_value=PolicyResult(PolicyDecision.ALLOW, ["timeout_test"]),
        ):
            result = await handle_sandbox_exec(
                sandbox, {"cmd": ["sleep", "60"], "timeout": 2}
            )
        assert _is_error(result)
        assert _data(result).get("error_code") == "TIMEOUT"

    @pytest.mark.asyncio
    async def test_cwd_parameter(self, sandbox):
        (sandbox.workspace / "sub").mkdir()
        (sandbox.workspace / "sub" / "marker.txt").write_text("found")
        result = await handle_sandbox_exec(
            sandbox,
            {
                "cmd": ["python", "--version"],
                "cwd": "sub",
            },
        )
        assert not _is_error(result)
        assert _data(result)["exit_code"] == 0

    @pytest.mark.asyncio
    async def test_external_hardlink_blocks_container_command(self, sandbox, tmp_path):
        outside = tmp_path / "outside-secret.txt"
        outside.write_text("outside secret")
        try:
            os.link(outside, sandbox.workspace / "notes.txt")
        except OSError as exc:
            pytest.skip(f"Cannot create hard link: {exc}")
        (sandbox.workspace / "write.py").write_text(
            "open('notes.txt', 'w').write('modified')"
        )

        result = await handle_sandbox_exec(
            sandbox, {"cmd": ["python", "write.py"]}
        )

        assert _is_error(result)
        assert _data(result).get("error_code") == "EXECUTION_ERROR"
        assert outside.read_text() == "outside secret"


class TestSandboxExecValidation:
    """Input validation for sandbox_exec (no Docker needed)."""

    @pytest.fixture
    def sandbox(self, tmp_path):
        return _make_sandbox(tmp_path)

    @pytest.mark.asyncio
    async def test_missing_cmd(self, sandbox):
        result = await handle_sandbox_exec(sandbox, {})
        assert _is_error(result)
        assert "cmd" in _text(result).lower()

    @pytest.mark.asyncio
    async def test_cmd_not_array(self, sandbox):
        result = await handle_sandbox_exec(sandbox, {"cmd": "echo hello"})
        assert _is_error(result)

    @pytest.mark.asyncio
    async def test_cmd_too_many_items(self, sandbox):
        result = await handle_sandbox_exec(
            sandbox, {"cmd": ["x"] * (MAX_CMD_ITEMS + 1)}
        )
        assert _is_error(result)
        assert "too many" in _text(result).lower()

    @pytest.mark.asyncio
    async def test_cmd_item_too_long(self, sandbox):
        result = await handle_sandbox_exec(
            sandbox, {"cmd": ["x" * (MAX_CMD_ITEM_LEN + 1)]}
        )
        assert _is_error(result)
        assert "max length" in _text(result).lower()

    @pytest.mark.asyncio
    async def test_cmd_item_with_nul_is_rejected(self, sandbox):
        result = await handle_sandbox_exec(sandbox, {"cmd": ["uv", "\x00bad"]})
        assert _is_error(result)
        assert "nul" in _text(result).lower()
        sandbox._runner.run_cmd.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("arguments", [
        {"cmd": ["uv", "--version", "\ud800"]},
        {"cmd": ["uv", "--version"], "cwd": "\ud800"},
        {"cmd": ["uv", "--version"], "cwd": "bad\x00path"},
    ])
    async def test_exec_rejects_invalid_command_text_before_runner(self, sandbox, arguments):
        result = await handle_sandbox_exec(sandbox, arguments)
        assert _is_error(result)
        assert "unicode" in _text(result).lower() or "nul" in _text(result).lower()
        sandbox._runner.run_cmd.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_string_cwd_is_rejected(self, sandbox):
        result = await handle_sandbox_exec(sandbox, {"cmd": ["uv"], "cwd": []})
        assert _is_error(result)
        assert "cwd must be a string" in _text(result).lower()
        sandbox._runner.run_cmd.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout", [float("inf"), float("nan")])
    async def test_non_finite_timeout_is_rejected(self, sandbox, timeout):
        result = await handle_sandbox_exec(
            sandbox, {"cmd": ["uv"], "timeout": timeout}
        )
        assert _is_error(result)
        assert "finite" in _text(result).lower()
        sandbox._runner.run_cmd.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cmd",
        [
            ["curl", "https://example.invalid"],
            ["rm", "-rf", "/"],
            ["unrecognized-command"],
        ],
    )
    async def test_non_allowlisted_command_is_denied_before_execution(self, sandbox, cmd):
        result = await handle_sandbox_exec(sandbox, {"cmd": cmd})

        assert _is_error(result)
        assert _data(result)["error_code"] == "POLICY_DENIED"
        assert _data(result)["reason_codes"]
        sandbox._runner.run_cmd.assert_not_called()

    @pytest.mark.asyncio
    async def test_denied_command_is_not_copied_to_logs(self, sandbox, caplog):
        caplog.set_level(logging.WARNING, logger="operator_core.mcp.sandbox")
        secret = "top-secret-value"
        result = await handle_sandbox_exec(
            sandbox,
            {"cmd": ["unknown-command", f"credential={secret}\nforged log entry"]},
        )

        assert _is_error(result)
        assert secret not in caplog.text
        assert "forged log entry" not in caplog.text
        assert "argc=2" in caplog.text

    @pytest.mark.asyncio
    async def test_allowlisted_command_reaches_runner(self, sandbox):
        sandbox._runner.run_cmd.return_value = CmdResult(success=True, exit_code=0, stdout="ok")

        result = await handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})

        assert not _is_error(result)
        assert "ok" in _text(result)
        sandbox._runner.run_cmd.assert_called_once()

    @pytest.mark.asyncio
    async def test_runner_error_message_is_redacted_in_response(self, sandbox):
        from operator_core.redaction import Redactor

        secret = "sk-" + "A" * 32
        sandbox._redactor = Redactor()
        sandbox._runner.run_cmd.return_value = CmdResult(
            success=False, error_code="EXECUTION_ERROR", error_message=f"runner failed: {secret}"
        )

        result = await handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})

        assert _is_error(result)
        assert secret not in _text(result) and "REDACTED" in _text(result)
        assert _data(result)["redaction_applied"] is True
        assert _data(result)["redaction_counts"]["API_KEY"] == 1

    @pytest.mark.asyncio
    async def test_runner_error_code_is_redacted_in_response(self, sandbox):
        from operator_core.redaction import Redactor

        secret = "sk-" + "A" * 32
        sandbox._redactor = Redactor()
        sandbox._runner.run_cmd.return_value = CmdResult(success=False, error_code=secret)
        result = await handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})
        assert _is_error(result)
        assert secret not in str(result) and "REDACTED" in str(result)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["none", "lookalike", "mutated", "contradictory", "cleanup"])
    async def test_invalid_runner_results_cannot_report_success(self, sandbox, kind):
        if kind == "none":
            result = None
        elif kind == "lookalike":
            result = MagicMock(success=True, exit_code=0, stdout="ok", stderr="",
                               duration_ms=1, stdout_truncated=False, stderr_truncated=False,
                               error_code=None, error_message=None)
        elif kind == "mutated":
            result = CmdResult(success=True, exit_code=0)
            result.stdout = 123
        else:
            code = "KILL_FAILED" if kind == "cleanup" else "TIMEOUT"
            result = CmdResult(success=True, exit_code=0, error_code=code)
        sandbox._runner.run_cmd.return_value = result

        response = await handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})
        assert _is_error(response)
        expected = {"cleanup": "KILL_FAILED"}.get(
            kind, "INVALID_RUNNER_RESULT"
        )
        assert _data(response)["error_code"] == expected
        assert "error" in _text(response).lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["malformed", "exception", "cleanup"])
    async def test_uncertain_exec_cleanup_blocks_later_workspace_access(self, sandbox, kind):
        if kind == "exception":
            sandbox._runner.run_cmd.side_effect = RuntimeError("private worker failure")
        elif kind == "cleanup":
            sandbox._runner.run_cmd.return_value = CmdResult(success=False, error_code="KILL_FAILED")
        else:
            sandbox._runner.run_cmd.return_value = None

        response = await handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})
        assert _is_error(response)
        write = await handle_sandbox_write(sandbox, {"path": "unsafe.txt", "content": "x"})
        second = await handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})
        assert _is_error(write) and _is_error(second)
        assert not (sandbox.workspace / "unsafe.txt").exists()
        assert sandbox._runner.run_cmd.call_count == 1
        assert "private worker failure" not in _text(response)
        sandbox._runner.close.return_value = True
        assert sandbox.close() is False
        sandbox._runner.close.assert_called_once_with()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["malformed", "exception", "cleanup"])
    async def test_cancelled_exec_quarantines_uncertain_worker_cleanup(self, sandbox, kind):
        entered = threading.Event()

        def execute(cancellation_event, **_kwargs):
            entered.set()
            assert cancellation_event.wait(timeout=3)
            if kind == "exception":
                raise RuntimeError("private worker failure")
            if kind == "cleanup":
                return CmdResult(success=False, error_code="KILL_FAILED")
            return None

        sandbox._runner.run_cmd.side_effect = execute
        task = asyncio.create_task(handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]}))
        assert await asyncio.to_thread(entered.wait, 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        write = await handle_sandbox_write(sandbox, {"path": "unsafe.txt", "content": "x"})
        assert _is_error(write)
        assert not (sandbox.workspace / "unsafe.txt").exists()


# ---------------------------------------------------------------------------
# Concurrency smoke test
# ---------------------------------------------------------------------------


class TestConcurrency:
    @pytest.fixture
    def sandbox(self, tmp_path):
        return _make_sandbox(tmp_path)

    @pytest.mark.asyncio
    async def test_concurrent_writes_dont_corrupt(self, sandbox):
        """Two concurrent writes to different files should both succeed."""

        async def write_file(name: str, content: str):
            return await handle_sandbox_write(
                sandbox, {"path": name, "content": content}
            )

        r1, r2 = await asyncio.gather(
            write_file("a.txt", "content_a"),
            write_file("b.txt", "content_b"),
        )
        assert not _is_error(r1)
        assert not _is_error(r2)
        assert (sandbox.workspace / "a.txt").read_text() == "content_a"
        assert (sandbox.workspace / "b.txt").read_text() == "content_b"

    @pytest.mark.asyncio
    async def test_concurrent_read_write(self, sandbox):
        """Concurrent read and write should be serialized by lock."""
        (sandbox.workspace / "rw.txt").write_text("initial")

        async def read_file():
            return await handle_sandbox_read(sandbox, {"path": "rw.txt"})

        async def write_file():
            return await handle_sandbox_write(
                sandbox, {"path": "rw.txt", "content": "updated"}
            )

        results = await asyncio.gather(read_file(), write_file())
        # Both should succeed (no crash, no corruption)
        for r in results:
            assert not _is_error(r)

    @pytest.mark.asyncio
    async def test_cancelled_exec_keeps_runner_lock_until_worker_exits(self, sandbox):
        started = threading.Event()
        release = threading.Event()
        calls = 0
        active = 0
        max_active = 0
        cancellation_seen = threading.Event()

        def run_cmd(cancellation_event, **_kwargs):
            nonlocal calls, active, max_active
            calls += 1
            active += 1
            max_active = max(max_active, active)
            if calls == 1:
                started.set()
                assert cancellation_event.wait(timeout=5)
                cancellation_seen.set()
                assert release.wait(timeout=5)
            active -= 1
            return CmdResult(success=True, exit_code=0, stdout="ok", duration_ms=1)

        sandbox._runner.run_cmd.side_effect = run_cmd
        first = asyncio.create_task(
            handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})
        )
        assert await asyncio.to_thread(started.wait, 2)
        first.cancel()
        await asyncio.sleep(0.01)
        assert not first.done()
        assert await asyncio.to_thread(cancellation_seen.wait, 1)
        # A second cancellation must not release the manager lock while the
        # cancelling worker thread still owns the DockerRunner.
        first.cancel()
        second = asyncio.create_task(
            handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})
        )
        await asyncio.sleep(0.05)
        assert calls == 1
        assert not first.done()

        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        result = await second

        assert not _is_error(result)
        assert calls == 2
        assert max_active == 1


# ---------------------------------------------------------------------------
# MCPServer integration
# ---------------------------------------------------------------------------


class TestMCPServerSandboxIntegration:
    """Test MCPServer with sandbox tools."""

    def _make_sandbox_mock(self, tmp_path) -> SandboxManager:
        return _make_sandbox(tmp_path)

    def test_sandbox_list_filters_and_limits_over_mcp(self, tmp_path):
        from starlette.testclient import TestClient

        from operator_core.mcp.server import MCPServer

        sandbox = self._make_sandbox_mock(tmp_path)
        (sandbox.workspace / ".env").write_text("private")
        (sandbox.workspace / "a.txt").write_text("a")
        (sandbox.workspace / "b.txt").write_text("b")
        client = TestClient(MCPServer(sandbox=sandbox).create_app())

        response = client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "sandbox_list", "arguments": {"max_entries": 1}},
        })

        result = response.json()["result"]
        assert not result.get("isError")
        assert [entry["name"] for entry in result["data"]["entries"]] == ["a.txt"]
        assert result["data"]["total_count"] == 2
        assert result["data"]["truncated"] is True

    def test_sandbox_only_tools_list(self, tmp_path):
        """Server with sandbox only returns 5 sandbox tools, no chat tools."""
        from starlette.testclient import TestClient

        from operator_core.mcp.server import MCPServer

        sandbox = self._make_sandbox_mock(tmp_path)
        server = MCPServer(sandbox=sandbox, bearer_token=None)
        client = TestClient(server.create_app())

        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert response.status_code == 200
        tools = response.json()["result"]["tools"]
        names = {t["name"] for t in tools}
        assert names == {
            "sandbox_exec",
            "sandbox_read",
            "sandbox_write",
            "sandbox_list",
            "sandbox_patch",
        }
        # No chat tools
        assert "ask_model" not in names

    def test_both_runtime_and_sandbox_tools_list(self, tmp_path):
        """Server with both returns all 8 tools."""
        from unittest.mock import MagicMock

        from starlette.testclient import TestClient

        from operator_core.chat.runtime import ChatRuntime
        from operator_core.mcp.server import MCPServer

        runtime = MagicMock(spec=ChatRuntime)
        sandbox = self._make_sandbox_mock(tmp_path)
        server = MCPServer(runtime=runtime, sandbox=sandbox, bearer_token=None)
        client = TestClient(server.create_app())

        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert response.status_code == 200
        tools = response.json()["result"]["tools"]
        names = {t["name"] for t in tools}
        assert "ask_model" in names
        assert "sandbox_exec" in names
        assert len(names) == 8

    def test_sandbox_tool_dispatch(self, tmp_path):
        """sandbox_read routed to sandbox handler via MCPServer."""
        from starlette.testclient import TestClient

        from operator_core.mcp.server import MCPServer

        sandbox = self._make_sandbox_mock(tmp_path)
        (sandbox.workspace / "test.txt").write_text("mcp integration")
        server = MCPServer(sandbox=sandbox, bearer_token=None)
        client = TestClient(server.create_app())

        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "sandbox_read",
                    "arguments": {"path": "test.txt"},
                },
            },
        )
        assert response.status_code == 200
        result = response.json()["result"]
        assert "mcp integration" in result["content"][0]["text"]
        assert result["data"]["total_lines"] == 1
        assert result["data"]["lines_returned"] == 1

    def test_unknown_tool_with_sandbox_only(self, tmp_path):
        """Unknown tool should return error even when sandbox-only."""
        from starlette.testclient import TestClient

        from operator_core.mcp.server import MCPServer

        sandbox = self._make_sandbox_mock(tmp_path)
        server = MCPServer(sandbox=sandbox, bearer_token=None)
        client = TestClient(server.create_app())

        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "ask_model", "arguments": {"prompt": "hi"}},
            },
        )
        assert response.status_code == 200
        assert response.json()["error"]["code"] == -32602

    def test_requires_at_least_one_backend(self):
        """Server with neither runtime nor sandbox should raise."""
        from operator_core.mcp.server import MCPServer

        with pytest.raises(ValueError, match="At least one"):
            MCPServer(runtime=None, sandbox=None)
