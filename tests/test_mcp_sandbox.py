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

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sandbox(tmp_path: Path) -> SandboxManager:
    """Create a SandboxManager with mocked DockerRunner (no real Docker)."""
    with patch("operator_core.mcp.sandbox.DockerRunner") as mock_cls:
        mock_runner = MagicMock()
        mock_runner._tainted = False
        mock_cls.return_value = mock_runner
        sandbox = SandboxManager(workspace=tmp_path / "ws")
    return sandbox


def _is_error(result: dict) -> bool:
    return result.get("isError", False)


def _text(result: dict) -> str:
    return result["content"][0]["text"]


def _data(result: dict) -> dict:
    return result.get("data", {})


# ---------------------------------------------------------------------------
# SandboxManager init
# ---------------------------------------------------------------------------


class TestSandboxManagerInit:
    def test_workspace_created(self, tmp_path):
        ws = tmp_path / "new_ws"
        sandbox = _make_sandbox(tmp_path)
        assert sandbox.workspace.exists()
        assert sandbox.workspace.is_dir()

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
    async def test_read_existing_file(self, sandbox):
        (sandbox.workspace / "hello.txt").write_text("line1\nline2\nline3\n")
        result = await handle_sandbox_read(sandbox, {"path": "hello.txt"})
        assert not _is_error(result)
        assert "line1" in _text(result)
        assert _data(result)["total_lines"] == 3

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
    async def test_list_stops_scanning_after_entry_cap(self, sandbox, monkeypatch):
        for index in range(5):
            (sandbox.workspace / f"extra-{index}.txt").write_text("x")
        monkeypatch.setattr("operator_core.mcp.sandbox.MAX_LIST_SCAN_ENTRIES", 3)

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
        sandbox._runner.run_cmd.return_value = MagicMock(
            success=True,
            exit_code=0,
            stdout="ok",
            stderr="",
            duration_ms=1,
            stdout_truncated=False,
            stderr_truncated=False,
            error_code=None,
            error_message=None,
        )

        result = await handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})

        assert not _is_error(result)
        assert "ok" in _text(result)
        sandbox._runner.run_cmd.assert_called_once()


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

        def run_cmd(**_kwargs):
            nonlocal calls, active, max_active
            calls += 1
            active += 1
            max_active = max(max_active, active)
            if calls == 1:
                started.set()
                assert release.wait(timeout=5)
            active -= 1
            return MagicMock(
                success=True,
                exit_code=0,
                stdout="ok",
                stderr="",
                duration_ms=1,
                stdout_truncated=False,
                stderr_truncated=False,
                error_code=None,
                error_message=None,
            )

        sandbox._runner.run_cmd.side_effect = run_cmd
        first = asyncio.create_task(
            handle_sandbox_exec(sandbox, {"cmd": ["uv", "--version"]})
        )
        assert await asyncio.to_thread(started.wait, 2)
        first.cancel()
        await asyncio.sleep(0)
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
